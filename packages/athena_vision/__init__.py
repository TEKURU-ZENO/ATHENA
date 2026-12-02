"""ATHENA Engine I (Phase 2.2): spatial pathology features from REAL TCGA-LUAD H&E pixels
+ MoNuSeg external validation + tile-sampling & stain-variation diagnostics.

Pipeline (per full-resolution 512 px tile downloaded from the GDC Deep Zoom tile server):
  RGB -> background mask -> colour deconvolution (Ruifrok & Johnston; skimage.rgb2hed) -> hematoxylin channel
  -> Otsu threshold inside tissue -> morphological clean-up -> distance-transform watershed (instance split)
  -> regionprops per nucleus -> Delaunay graph on real centroids (edges pruned at 3x median NN distance)
  -> slide-level aggregation over tiles.

Limitations that must accompany any result built on these features:
- Classical (non-learned) segmentation; benchmarked against MoNuSeg 2018 expert nuclei annotations
  (14 multi-organ H&E slides including TCGA-LUAD) via `benchmark_monuseg()`.
- Microns-per-pixel is not exposed by the GDC tile API, so sizes are in pixels. Morphological classes use
  slide-normalised size thresholds and are HEURISTIC labels, not validated cell types:
    small_round   (area < 0.6 x slide median, eccentricity < 0.75)  ~ lymphocyte-like
    large         (area > 1.8 x slide median)                         ~ atypical/tumour-like
    elongated     (eccentricity > 0.90)                               ~ stromal/fibroblast-like
    other
- Only ~3 tiles per slide (tissue-region random sample), i.e. a small fraction of each slide;
  within-slide sampling variance is measured by `assess_tile_sampling_and_stain_variation()`.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, cKDTree
from skimage.color import lab2rgb, rgb2hed, rgb2lab
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import disk, opening, remove_small_holes, remove_small_objects
from skimage.segmentation import watershed

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
PROCESSED = ROOT / "data" / "processed"
GRAPH_DIR = PROCESSED / "wsi_graphs"
CLASSES = ["small_round", "large", "elongated", "other"]

# Default Reinhard LAB template (target L, a, b mean/std in H&E tissue)
DEFAULT_REINHARD_STATS = {
    "mean": np.array([62.0, 20.0, -10.0], dtype=np.float64),
    "std": np.array([18.0, 12.0, 8.0], dtype=np.float64),
}


def reinhard_stain_normalize(rgb: np.ndarray, target_stats: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Reinhard et al. (2001) CIE LAB color normalization inside foreground tissue pixels."""
    stats = target_stats or DEFAULT_REINHARD_STATS
    arr = rgb[..., :3].astype(np.float64) / 255.0
    tissue = (arr.max(-1) < 0.90) | ((arr.max(-1) - arr.min(-1)) > 0.10)
    if tissue.sum() < 200:
        return rgb[..., :3]
    lab = rgb2lab(np.clip(arr, 0.0, 1.0))
    src_mean = lab[tissue].mean(axis=0)
    src_std = np.maximum(lab[tissue].std(axis=0), 1e-4)
    norm_lab = lab.copy()
    norm_lab[tissue] = (lab[tissue] - src_mean) / src_std * stats["std"] + stats["mean"]
    out = np.clip(lab2rgb(norm_lab) * 255.0, 0, 255).astype(np.uint8)
    return out


def segment_nuclei(rgb: np.ndarray, min_area: int = 30, stain_normalize: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (label image, hematoxylin channel, tissue fraction)."""
    if stain_normalize:
        rgb = reinhard_stain_normalize(rgb)
    rgb = rgb[..., :3].astype(np.float64) / 255.0
    tissue = (rgb.max(-1) < 0.90) | ((rgb.max(-1) - rgb.min(-1)) > 0.10)
    hema = rgb2hed(np.clip(rgb, 1e-6, 1.0))[..., 0]
    vals = hema[tissue]
    if vals.size < 500 or np.ptp(vals) < 1e-6:
        return np.zeros(hema.shape, dtype=np.int32), hema, float(tissue.mean())
    fg = (hema > threshold_otsu(vals)) & tissue
    fg = opening(fg, disk(2))
    fg = remove_small_objects(fg, max_size=min_area)
    fg = remove_small_holes(fg, max_size=64)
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


def _relabel_contiguous(labels: np.ndarray) -> np.ndarray:
    """Remap arbitrary non-zero instance IDs to contiguous 1..K."""
    uniq = np.unique(labels)
    uniq = uniq[uniq > 0]
    if len(uniq) == 0:
        return np.zeros_like(labels, dtype=np.int32)
    remap = np.zeros(int(uniq.max()) + 1, dtype=np.int32)
    remap[uniq] = np.arange(1, len(uniq) + 1, dtype=np.int32)
    return remap[labels]


def evaluate_instance_segmentation(gt_labels: np.ndarray, pred_labels: np.ndarray, iou_thresh: float = 0.5) -> dict[str, float]:
    """Compute detection Precision/Recall/F1, Panoptic Quality (PQ = DQ * SQ), and AJI (Kumar et al. 2017)."""
    gt = _relabel_contiguous(np.asarray(gt_labels, dtype=np.int32))
    pr = _relabel_contiguous(np.asarray(pred_labels, dtype=np.int32))
    n_gt = int(gt.max())
    n_pr = int(pr.max())
    if n_gt == 0 and n_pr == 0:
        return {"n_gt": 0, "n_pred": 0, "tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "dq": 1.0, "sq": 1.0, "pq": 1.0, "aji": 1.0}
    if n_gt == 0 or n_pr == 0:
        return {"n_gt": n_gt, "n_pred": n_pr, "tp": 0, "fp": n_pr, "fn": n_gt, "precision": 0.0, "recall": 0.0, "f1": 0.0, "dq": 0.0, "sq": 0.0, "pq": 0.0, "aji": 0.0}

    gt_areas = np.bincount(gt.ravel(), minlength=n_gt + 1)
    pr_areas = np.bincount(pr.ravel(), minlength=n_pr + 1)

    overlap = (gt > 0) & (pr > 0)
    stride = n_pr + 1
    pair_codes = gt[overlap].astype(np.int64) * stride + pr[overlap].astype(np.int64)
    uniq_codes, counts = np.unique(pair_codes, return_counts=True)

    # Sparse lookup per GT instance
    by_gt: dict[int, list[tuple[int, int, float]]] = {}
    candidates: list[tuple[float, int, int]] = []
    for code, inter_val in zip(uniq_codes, counts):
        g = int(code // stride)
        p = int(code % stride)
        inter = int(inter_val)
        union = int(gt_areas[g] + pr_areas[p] - inter)
        iou = inter / max(union, 1)
        by_gt.setdefault(g, []).append((p, inter, union))
        if iou > iou_thresh:
            candidates.append((iou, g, p))

    # 1-to-1 matching for PQ and Detection F1 (unique when iou_thresh >= 0.5)
    candidates.sort(reverse=True)
    matched_g, matched_p, matched_ious = set(), set(), []
    for iou, g, p in candidates:
        if g not in matched_g and p not in matched_p:
            matched_g.add(g)
            matched_p.add(p)
            matched_ious.append(iou)

    tp = len(matched_ious)
    fp = n_pr - tp
    fn = n_gt - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    dq = tp / max(tp + 0.5 * fp + 0.5 * fn, 1.0)
    sq = float(np.mean(matched_ious)) if tp > 0 else 0.0
    pq = dq * sq

    # Aggregated Jaccard Index (Kumar et al. 2017)
    c_sum, u_sum = 0, 0
    used_pr: set[int] = set()
    for g in range(1, n_gt + 1):
        hits = by_gt.get(g)
        if not hits:
            u_sum += int(gt_areas[g])
            continue
        best_p, best_inter, best_union = max(hits, key=lambda x: x[1] / max(x[2], 1))
        c_sum += best_inter
        u_sum += best_union
        used_pr.add(best_p)
    for p in range(1, n_pr + 1):
        if p not in used_pr:
            u_sum += int(pr_areas[p])
    aji = c_sum / max(u_sum, 1)

    return {
        "n_gt": n_gt, "n_pred": n_pr, "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "dq": round(dq, 4), "sq": round(sq, 4), "pq": round(pq, 4), "aji": round(aji, 4),
    }


def benchmark_monuseg(parquet_path: Path | None = None, write: bool = True) -> dict[str, Any]:
    """Benchmark `segment_nuclei` on real expert-annotated MoNuSeg 2018 test images (14 slides)."""
    import pyarrow.parquet as pq

    p_path = parquet_path or (RAW / "monuseg_test.parquet")
    if not p_path.exists():
        return {"available": False, "reason": f"Missing {p_path}"}

    rows = pq.read_table(p_path).to_pylist()
    per_slide_raw, per_slide_norm = [], []
    for row in rows:
        patient = str(row["patient"])
        rgb = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
        gt = np.zeros(rgb.shape[:2], dtype=np.int32)
        for idx, inst in enumerate(row["instances"], start=1):
            mask = np.asarray(Image.open(io.BytesIO(inst["bytes"]))) > 0
            gt[mask] = idx

        pred_raw, _, _ = segment_nuclei(rgb, min_area=30, stain_normalize=False)
        m_raw = evaluate_instance_segmentation(gt, pred_raw)
        m_raw["patient"] = patient
        m_raw["is_tcga_luad"] = patient.startswith(("TCGA-44", "TCGA-69"))
        per_slide_raw.append(m_raw)

        pred_norm, _, _ = segment_nuclei(rgb, min_area=30, stain_normalize=True)
        m_norm = evaluate_instance_segmentation(gt, pred_norm)
        m_norm["patient"] = patient
        per_slide_norm.append(m_norm)

    def _agg(slides: list[dict[str, Any]]) -> dict[str, Any]:
        keys = ["precision", "recall", "f1", "dq", "sq", "pq", "aji"]
        out = {f"{k}_mean": round(float(np.mean([s[k] for s in slides])), 4) for k in keys}
        out.update({f"{k}_sd": round(float(np.std([s[k] for s in slides])), 4) for k in keys})
        out["total_gt_nuclei"] = int(sum(s["n_gt"] for s in slides))
        out["total_pred_nuclei"] = int(sum(s["n_pred"] for s in slides))
        return out

    luad_only = [s for s in per_slide_raw if s["is_tcga_luad"]]
    result = {
        "available": True,
        "dataset": "RationAI/MoNuSeg (MoNuSeg 2018 official test split)",
        "origin": "DERIVED_FROM_OBSERVED",
        "n_images": len(per_slide_raw),
        "n_tcga_luad_images": len(luad_only),
        "raw_otsu_watershed_summary": _agg(per_slide_raw),
        "reinhard_normalized_summary": _agg(per_slide_norm),
        "tcga_luad_subset_slides": luad_only,
        "per_slide_raw": per_slide_raw,
        "limitations": [
            "Classical color deconvolution + Otsu + distance-transform watershed without learned boundary model.",
            "Lower SQ/AJI/PQ reflects under/over-splitting of touching chromatin-dense nuclei vs learned deep models.",
        ],
    }
    if write:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        (PROCESSED / "monuseg_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def assess_tile_sampling_and_stain_variation() -> dict[str, Any]:
    """Quantify within-slide 3-tile sampling variance and stain-normalization sensitivity on real TCGA-LUAD tiles."""
    m_path = MANIFESTS / "wsi_fullres_tiles_manifest.json"
    recs = [r for r in json.loads(m_path.read_text(encoding="utf-8")) if "error" not in r]
    by_slide: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_slide.setdefault(r["submitter_id"], []).append(r)

    per_tile_rows: list[dict[str, Any]] = []
    slide_raw_feats, slide_norm_feats = [], []
    hema_means, tss_codes = [], []

    for sub_id, tiles in sorted(by_slide.items()):
        tss = sub_id.split("-")[1] if "-" in sub_id else "UNK"
        segs_raw, segs_norm = [], []
        for t in tiles:
            rgb = np.asarray(Image.open(ROOT / t["tile_path"]).convert("RGB"))
            labels, hema, tf = segment_nuclei(rgb, stain_normalize=False)
            df = nuclei_table(labels, hema)
            if len(df) >= 10:
                segs_raw.append((df, tf * rgb.shape[0] * rgb.shape[1]))
            labels_n, hema_n, tf_n = segment_nuclei(rgb, stain_normalize=True)
            df_n = nuclei_table(labels_n, hema_n)
            if len(df_n) >= 10:
                segs_norm.append((df_n, tf_n * rgb.shape[0] * rgb.shape[1]))

        if not segs_raw:
            continue
        med_r = float(np.median(np.concatenate([d["area_px"].to_numpy() for d, _ in segs_raw])))
        tf_list = []
        for idx_t, (df_t, t_px) in enumerate(segs_raw):
            cls_t = classify(df_t, med_r)
            edges_t = delaunay_edges(df_t[["x", "y"]].to_numpy())
            f_t = graph_features(df_t, cls_t, edges_t, t_px, med_r)
            f_t["submitter_id"] = sub_id
            f_t["tile_idx"] = idx_t
            per_tile_rows.append(f_t)
            tf_list.append(f_t)
            hema_means.append(f_t["hematoxylin_mean"])
            tss_codes.append(tss)

        # Slide-level aggregate (raw vs normalized)
        def _agg_slide(segs: list[tuple[pd.DataFrame, float]]) -> dict[str, float]:
            med = float(np.median(np.concatenate([d["area_px"].to_numpy() for d, _ in segs])))
            tfs, ws = [], []
            for d, px in segs:
                c = classify(d, med)
                e = delaunay_edges(d[["x", "y"]].to_numpy())
                tfs.append(graph_features(d, c, e, px, med))
                ws.append(len(d))
            df_s = pd.DataFrame(tfs)
            w = np.asarray(ws, float)
            return {col: float(np.nansum(df_s[col].to_numpy() * w) / max(w[~np.isnan(df_s[col].to_numpy())].sum(), 1.0))
                    for col in PATHOLOGY_FEATURES}

        if segs_norm:
            slide_raw_feats.append(_agg_slide(segs_raw))
            slide_norm_feats.append(_agg_slide(segs_norm))

    pt_df = pd.DataFrame(per_tile_rows)
    multi = pt_df.groupby("submitter_id").filter(lambda g: len(g) >= 2)
    check_cols = ["nuclei_per_10k_tissue_px", "area_rel_mean", "eccentricity_mean", "mean_degree", "large_small_round_contact"]
    within_cv, one_vs_all_r = {}, {}
    first_tile_df = multi[multi["tile_idx"] == 0].set_index("submitter_id")
    all_tile_mean = multi.groupby("submitter_id")[check_cols].mean()

    for col in check_cols:
        cvs = multi.groupby("submitter_id")[col].apply(lambda s: float(s.std(ddof=1) / max(abs(s.mean()), 1e-6))).dropna()
        within_cv[col] = round(float(cvs.median()), 4)
        common = first_tile_df.index.intersection(all_tile_mean.index)
        a = first_tile_df.loc[common, col].to_numpy(float)
        b = all_tile_mean.loc[common, col].to_numpy(float)
        mask = np.isfinite(a) & np.isfinite(b)
        one_vs_all_r[col] = round(float(np.corrcoef(a[mask], b[mask])[0, 1]), 4) if mask.sum() > 3 else None

    raw_df = pd.DataFrame(slide_raw_feats)
    norm_df = pd.DataFrame(slide_norm_feats)
    stain_corr = {}
    for col in check_cols:
        a, b = raw_df[col].to_numpy(float), norm_df[col].to_numpy(float)
        m = np.isfinite(a) & np.isfinite(b)
        stain_corr[col] = round(float(np.corrcoef(a[m], b[m])[0, 1]), 4) if m.sum() > 3 else None

    hema_arr = np.asarray(hema_means, float)
    tss_df = pd.DataFrame({"tss": tss_codes, "hema": hema_arr})
    tss_summary = tss_df.groupby("tss")["hema"].agg(["count", "mean", "std"]).reset_index()
    tss_multi = tss_summary[tss_summary["count"] >= 3].to_dict(orient="records")

    return {
        "n_slides_evaluated": int(pt_df["submitter_id"].nunique()),
        "n_slides_with_multi_tiles": int(multi["submitter_id"].nunique()),
        "total_valid_tiles": len(pt_df),
        "within_slide_median_cv": within_cv,
        "single_tile_vs_3tile_mean_pearson_r": one_vs_all_r,
        "hematoxylin_intensity_across_tiles": {
            "mean": round(float(hema_arr.mean()), 4),
            "sd": round(float(hema_arr.std()), 4),
            "iqr": round(float(np.percentile(hema_arr, 75) - np.percentile(hema_arr, 25)), 4),
        },
        "reinhard_stain_norm_vs_raw_pearson_r": stain_corr,
        "tissue_source_site_stain_batches": tss_multi,
    }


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
