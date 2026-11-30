"""ATHENA Engine I (Phase 2): spatial pathology features from REAL TCGA-LUAD H&E pixels.

Pipeline (per full-resolution 512 px tile downloaded from the GDC Deep Zoom tile server):
  RGB -> background mask -> colour deconvolution (Ruifrok & Johnston; skimage.rgb2hed) -> hematoxylin channel
  -> Otsu threshold inside tissue -> morphological clean-up -> distance-transform watershed (instance split)
  -> regionprops per nucleus -> Delaunay graph on real centroids (edges pruned at 3x median NN distance)
  -> slide-level aggregation over tiles.

Limitations that must accompany any result built on these features:
- Classical (non-learned) segmentation; not benchmarked against expert nuclei annotations (e.g. MoNuSeg/PanNuke).
- Microns-per-pixel is not exposed by the GDC tile API, so sizes are in pixels. Morphological classes use
  slide-normalised size thresholds and are HEURISTIC labels, not validated cell types:
    small_round   (area < 0.6 x slide median, eccentricity < 0.75)  ~ lymphocyte-like
    large         (area > 1.8 x slide median)                         ~ atypical/tumour-like
    elongated     (eccentricity > 0.90)                               ~ stromal/fibroblast-like
    other
- Only ~3 tiles per slide (tissue-region random sample), i.e. a small fraction of each slide.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, cKDTree
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import binary_opening, disk, remove_small_holes, remove_small_objects
from skimage.segmentation import watershed

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "data" / "manifests"
PROCESSED = ROOT / "data" / "processed"
GRAPH_DIR = PROCESSED / "wsi_graphs"
CLASSES = ["small_round", "large", "elongated", "other"]


def segment_nuclei(rgb: np.ndarray, min_area: int = 30) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (label image, hematoxylin channel, tissue fraction)."""
    rgb = rgb[..., :3].astype(np.float64) / 255.0
    tissue = (rgb.max(-1) < 0.90) | ((rgb.max(-1) - rgb.min(-1)) > 0.10)
    hema = rgb2hed(np.clip(rgb, 1e-6, 1.0))[..., 0]
    vals = hema[tissue]
    if vals.size < 500 or np.ptp(vals) < 1e-6:
        return np.zeros(hema.shape, dtype=np.int32), hema, float(tissue.mean())
    fg = (hema > threshold_otsu(vals)) & tissue
    fg = binary_opening(fg, disk(2))
    fg = remove_small_objects(fg, min_size=min_area)
    fg = remove_small_holes(fg, area_threshold=64)
    dist = ndi.distance_transform_edt(fg)
    coords = peak_local_max(dist, min_distance=6, labels=ndi.label(fg)[0], exclude_border=False)
    markers = np.zeros(dist.shape, dtype=np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    labels = watershed(-dist, markers, mask=fg)
    return labels.astype(np.int32), hema, float(tissue.mean())


def nuclei_table(labels: np.ndarray, hema: np.ndarray, min_area: int = 30) -> pd.DataFrame:
    rows = []
    for rp in regionprops(labels, intensity_image=hema):
        if rp.area < min_area:
            continue
        rows.append({
            "y": rp.centroid[0], "x": rp.centroid[1], "area_px": float(rp.area),
            "eccentricity": float(rp.eccentricity), "solidity": float(rp.solidity),
            "hematoxylin_mean": float(rp.intensity_mean),
        })
    return pd.DataFrame(rows)


def delaunay_edges(xy: np.ndarray) -> np.ndarray:
    if len(xy) < 4:
        return np.zeros((0, 2), dtype=np.int64)
    tri = Delaunay(xy)
    e = set()
    for s in tri.simplices:
        for a in range(3):
            for b in range(a + 1, 3):
                u, v = sorted((int(s[a]), int(s[b])))
                e.add((u, v))
    edges = np.array(sorted(e), dtype=np.int64)
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    cutoff = 3.0 * float(np.median(nn))
    lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    return edges[lengths <= cutoff]


def classify(df: pd.DataFrame, slide_median_area: float) -> np.ndarray:
    cls = np.full(len(df), 3, dtype=np.int64)
    a, ecc = df["area_px"].to_numpy(), df["eccentricity"].to_numpy()
    cls[ecc > 0.90] = 2
    cls[a > 1.8 * slide_median_area] = 1
    cls[(a < 0.6 * slide_median_area) & (ecc < 0.75)] = 0
    return cls


def graph_features(df: pd.DataFrame, cls: np.ndarray, edges: np.ndarray, tissue_px: float, slide_median_area: float) -> dict[str, float]:
    n = len(df)
    feats: dict[str, float] = {
        "n_nuclei": float(n),
        "nuclei_per_10k_tissue_px": 1e4 * n / max(tissue_px, 1.0),
        "area_rel_mean": float((df["area_px"] / slide_median_area).mean()),
        "area_cv": float(df["area_px"].std() / max(df["area_px"].mean(), 1e-6)),
        "eccentricity_mean": float(df["eccentricity"].mean()),
        "solidity_mean": float(df["solidity"].mean()),
        "hematoxylin_mean": float(df["hematoxylin_mean"].mean()),
    }
    for k, name in enumerate(CLASSES):
        feats[f"frac_{name}"] = float((cls == k).mean())
    if len(edges):
        deg = np.bincount(edges.ravel(), minlength=n)
        feats["mean_degree"] = float(deg.mean())
        xy = df[["x", "y"]].to_numpy()
        L = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
        feats["edge_len_rel_mean"] = float(L.mean() / np.sqrt(slide_median_area))
        cu, cv = cls[edges[:, 0]], cls[edges[:, 1]]
        large_edges = (cu == 1) | (cv == 1)
        feats["large_small_round_contact"] = float((((cu == 1) & (cv == 0)) | ((cu == 0) & (cv == 1))).sum() / max(large_edges.sum(), 1))
        feats["same_class_edge_frac"] = float((cu == cv).mean())
    else:
        feats.update({"mean_degree": 0.0, "edge_len_rel_mean": float("nan"), "large_small_round_contact": float("nan"), "same_class_edge_frac": float("nan")})
    return feats


def build_wsi_feature_table(write_graphs: bool = True) -> pd.DataFrame:
    """Run segmentation on every downloaded full-res tile and aggregate to one row per patient."""
    recs = [r for r in json.loads((MANIFESTS / "wsi_fullres_tiles_manifest.json").read_text(encoding="utf-8")) if "error" not in r]
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    by_slide: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_slide.setdefault(r["submitter_id"], []).append(r)

    rows = []
    for sub_id, tiles in sorted(by_slide.items()):
        segs = []
        for t in tiles:
            rgb = np.asarray(Image.open(ROOT / t["tile_path"]).convert("RGB"))
            labels, hema, tissue_frac = segment_nuclei(rgb)
            df = nuclei_table(labels, hema)
            if len(df) >= 10:
                segs.append((t, df, tissue_frac * rgb.shape[0] * rgb.shape[1]))
        if not segs:
            continue
        slide_median = float(np.median(np.concatenate([d["area_px"].to_numpy() for _, d, _ in segs])))
        tile_feats, weights, graph_json = [], [], []
        for t, df, tissue_px in segs:
            cls = classify(df, slide_median)
            edges = delaunay_edges(df[["x", "y"]].to_numpy())
            tile_feats.append(graph_features(df, cls, edges, tissue_px, slide_median))
            weights.append(len(df))
            graph_json.append({
                "tile_path": t["tile_path"], "tile_sha256": t["sha256"],
                "nodes": [{"id": i, "x": round(float(r.x), 1), "y": round(float(r.y), 1), "class": CLASSES[int(c)],
                           "area_px": round(float(r.area_px), 1)} for i, (r, c) in enumerate(zip(df.itertuples(), cls))],
                "edges": edges.tolist(),
            })
        tf = pd.DataFrame(tile_feats)
        w = np.asarray(weights, float)
        agg = {c: float(np.nansum(tf[c].to_numpy() * w) / w[~np.isnan(tf[c].to_numpy())].sum()) if c != "n_nuclei" else float(tf[c].sum())
               for c in tf.columns}
        agg.update({"submitter_id": sub_id, "n_tiles": len(segs), "slide_median_area_px": slide_median})
        rows.append(agg)
        if write_graphs:
            (GRAPH_DIR / f"{sub_id}.json").write_text(json.dumps({
                "submitter_id": sub_id, "origin": "DERIVED_FROM_OBSERVED",
                "method": "rgb2hed + Otsu + watershed; Delaunay pruned at 3x median NN distance; heuristic classes",
                "microns_per_pixel": None, "tiles": graph_json}), encoding="utf-8")
    out = pd.DataFrame(rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED / "wsi_nuclei_features.csv", index=False)
    return out


PATHOLOGY_FEATURES = [
    "nuclei_per_10k_tissue_px", "area_rel_mean", "area_cv", "eccentricity_mean", "solidity_mean",
    "hematoxylin_mean", "frac_small_round", "frac_large", "frac_elongated", "mean_degree",
    "edge_len_rel_mean", "large_small_round_contact", "same_class_edge_frac",
]


def load_patient_graph(submitter_id: str) -> dict[str, Any] | None:
    p = GRAPH_DIR / f"{submitter_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def to_pyg(graph_tile: dict[str, Any]):
    """Convert one real tile graph to a torch_geometric Data object (for GNN experiments)."""
    import torch
    from torch_geometric.data import Data

    nodes = graph_tile["nodes"]
    x = torch.tensor([[n["area_px"]] + [1.0 if n["class"] == c else 0.0 for c in CLASSES] for n in nodes], dtype=torch.float32)
    e = torch.tensor(graph_tile["edges"], dtype=torch.long).t()
    edge_index = torch.cat([e, e.flip(0)], dim=1) if e.numel() else torch.zeros((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index)
