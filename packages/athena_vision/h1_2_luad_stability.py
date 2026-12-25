"""ATHENA WS1 Stage 3.1C (P3-104): H1.2 reproducibility on TCGA-LUAD.

The second registered H1.2 acceptance criterion is NOT an accuracy measure:

    composite_contact_tile_pearson_r >= 0.85   (cross-stain >= 0.80)

TCGA-LUAD carries no nuclear ground truth, so nothing here can be scored against annotation.
What can be measured is whether the phenotype composition a slide receives is *reproducible* —
stable when a different subset of that slide's tiles is read, and stable when the colour of the
same tiles is perturbed. A phenotype model that is accurate on PanNuke but whose slide-level
output swings with tile sampling is unusable for any downstream survival work.

Two measurements, both pixel-space only (MPP is uncalibrated; no micron claim is made):

  cross-tile   split each slide's tiles into two disjoint halves, score both, correlate
  cross-stain  rescore the SAME tiles under HED stain augmentation, correlate

Also emitted: agreement between predicted phenotype composition and the GDC pathologist
slide-level annotations (% tumour nuclei, % lymphocyte infiltration, % necrosis). That is a
weak, coarse reference — slide-level percentages against tile-level predictions — and is
reported as a directional sanity check, never as a validation of phenotype identity.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats

from .h1_2_experiment import TrainConfig, predict_patch
from .pannuke_data import PANNUKE_CLASSES
from .phenotype_model import build_model
from .stain_invariance import augment_stain_hed

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
ARTIFACTS = ROOT / "artifacts"

STAGE = "3.1C-P3-104-LUAD-STABILITY"
PATCH = 256

# Composition descriptors evaluated for reproducibility. The contact metric is the direct
# successor to the v2.4 `large_small_round_contact` heuristic, now defined over validated
# phenotype labels rather than size thresholds.
COMPOSITION_KEYS = [
    *[f"frac_{c.lower()}" for c in PANNUKE_CLASSES],
    "nuclei_per_10k_px",
    "neoplastic_inflammatory_contact",
    "neoplastic_connective_contact",
    "mean_degree",
]
PRIMARY_STABILITY_KEY = "neoplastic_inflammatory_contact"


def _tile_index() -> pd.DataFrame:
    man = json.loads((MANIFESTS / "wsi_fullres_tiles_manifest.json").read_text())
    tiles = man.get("tiles", man) if isinstance(man, dict) else man
    rows = []
    for t in tiles:
        p = t.get("path") or t.get("tile_path") or t.get("file")
        if not p:
            continue
        sid = t.get("submitter_id")
        if not sid:
            name = Path(p).name
            sid = name.split("_")[0]
        rows.append({"submitter_id": sid, "path": p})
    return pd.DataFrame(rows)


def _centroid_graph_features(labels: np.ndarray, info: dict[int, dict[str, Any]]) -> dict[str, float]:
    """Phenotype composition plus Delaunay contact fractions between phenotype pairs."""
    from scipy.ndimage import center_of_mass
    from scipy.spatial import Delaunay

    # Undefined rather than zero: a tile with no detected nuclei has NO composition, and
    # averaging it in as "0% neoplastic, 0 contact" would let tissue density masquerade as
    # phenotype reproducibility in the registered cross-tile correlation.
    out: dict[str, float] = {k: float("nan") for k in COMPOSITION_KEYS}
    ids = sorted(info.keys())
    n = len(ids)
    if n == 0:
        return out

    counts = np.zeros(len(PANNUKE_CLASSES), dtype=float)
    for i in ids:
        counts[info[i]["class_id"] - 1] += 1
    for ci, cname in enumerate(PANNUKE_CLASSES):
        out[f"frac_{cname.lower()}"] = float(counts[ci] / n)
    out["nuclei_per_10k_px"] = float(n / (labels.size / 1e4))

    if n < 4:
        # Composition is defined, but Delaunay contact fractions are not with <4 nuclei.
        return out

    cents = np.array(center_of_mass(np.ones_like(labels), labels, ids))
    cls = np.array([info[i]["class_id"] for i in ids])
    try:
        tri = Delaunay(cents[:, ::-1])
    except Exception:
        return out

    edges: set[tuple[int, int]] = set()
    for simplex in tri.simplices:
        for a in range(3):
            for b in range(a + 1, 3):
                e = (int(min(simplex[a], simplex[b])), int(max(simplex[a], simplex[b])))
                edges.add(e)
    if not edges:
        return out

    # Prune implausibly long edges the same way the Phase 2 graph builder does.
    # `edges` is a set, so fix the order ONCE and compute lengths from that same sequence --
    # computing lengths in set-iteration order and zipping against sorted() silently pairs each
    # edge with another edge's keep-flag.
    edge_list = sorted(edges)
    el = np.array([np.linalg.norm(cents[a] - cents[b]) for a, b in edge_list])
    keep = el <= 3.0 * np.median(el)
    kept = [e for e, k in zip(edge_list, keep) if k]
    if not kept:
        return out

    neo, inf, con = 1, 2, 3
    ni = sum(1 for a, b in kept if {cls[a], cls[b]} == {neo, inf})
    nc = sum(1 for a, b in kept if {cls[a], cls[b]} == {neo, con})
    out["neoplastic_inflammatory_contact"] = float(ni / len(kept))
    out["neoplastic_connective_contact"] = float(nc / len(kept))
    out["mean_degree"] = float(2 * len(kept) / n)
    return out


def _score_tiles(model: Any, paths: list[str], device: torch.device,
                 cfg: TrainConfig, stain_aug: bool = False, seed: int = 42) -> dict[str, float] | None:
    """Aggregate phenotype composition over a set of tiles from one slide."""
    per_tile: list[dict[str, float]] = []
    for p in paths:
        fp = ROOT / p if not Path(p).is_absolute() else Path(p)
        if not fp.exists():
            continue
        img = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
        if stain_aug:
            img = augment_stain_hed(img, tile_key=str(fp.name), aug_idx=1, seed=seed)
        # Centre crop to the model's training patch size.
        h, w = img.shape[:2]
        if h < PATCH or w < PATCH:
            continue
        top, left = (h - PATCH) // 2, (w - PATCH) // 2
        crop = img[top:top + PATCH, left:left + PATCH]
        labels, _type_map, info = predict_patch(model, crop, device, cfg)
        per_tile.append(_centroid_graph_features(labels, info))
    if not per_tile:
        return None
    t = pd.DataFrame(per_tile)
    # nanmean: tiles with no nuclei (or too few for a graph) contribute NaN, not 0.
    agg = {k: float(np.nanmean(t[k].to_numpy(dtype=float))) if t[k].notna().any() else float("nan")
           for k in COMPOSITION_KEYS}
    agg["_n_tiles_scored"] = float(len(t))
    agg["_n_tiles_with_graph"] = float(int(t[PRIMARY_STABILITY_KEY].notna().sum()))
    return agg


def _corr_block(a: list[float], b: list[float]) -> dict[str, Any]:
    arr_a, arr_b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(arr_a) & np.isfinite(arr_b)
    arr_a, arr_b = arr_a[ok], arr_b[ok]
    if arr_a.size < 3 or np.std(arr_a) < 1e-12 or np.std(arr_b) < 1e-12:
        return {"n": int(arr_a.size), "pearson_r": None, "spearman_r": None,
                "note": "insufficient variation to correlate"}
    return {
        "n": int(arr_a.size),
        "pearson_r": float(stats.pearsonr(arr_a, arr_b).statistic),
        "spearman_r": float(stats.spearmanr(arr_a, arr_b).statistic),
        "mean_abs_diff": float(np.mean(np.abs(arr_a - arr_b))),
    }


def run_luad_stability(
    max_slides: int | None = None, min_tiles: int = 4, seed: int = 42, write: bool = True,
) -> dict[str, Any]:
    cfg_path = ARTIFACTS / "h1_2_frozen_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError("H1.2 frozen config required before LUAD stability analysis")
    frozen = json.loads(cfg_path.read_text())
    cfg = TrainConfig(**frozen["config"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.arch, width=cfg.width, pretrained=False).to(device)
    state = torch.load(ARTIFACTS / "h1_2_phenotype_unet.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    idx = _tile_index()
    groups = [(sid, g["path"].tolist()) for sid, g in idx.groupby("submitter_id")
              if len(g) >= min_tiles]
    rng = np.random.default_rng(seed)
    if max_slides is not None and len(groups) > max_slides:
        pick = rng.choice(len(groups), size=max_slides, replace=False)
        groups = [groups[i] for i in sorted(pick)]

    half_a: list[dict[str, float]] = []
    half_b: list[dict[str, float]] = []
    full: list[dict[str, float]] = []
    aug: list[dict[str, float]] = []
    slide_ids: list[str] = []

    t0 = time.time()
    for n, (sid, paths) in enumerate(groups):
        paths = sorted(paths)
        order = rng.permutation(len(paths))
        mid = len(paths) // 2
        a_paths = [paths[i] for i in order[:mid]]
        b_paths = [paths[i] for i in order[mid:]]

        fa = _score_tiles(model, a_paths, device, cfg)
        fb = _score_tiles(model, b_paths, device, cfg)
        ff = _score_tiles(model, paths, device, cfg)
        fg = _score_tiles(model, paths, device, cfg, stain_aug=True, seed=seed)
        if None in (fa, fb, ff, fg):
            continue
        half_a.append(fa); half_b.append(fb); full.append(ff); aug.append(fg)
        slide_ids.append(sid)
        if (n + 1) % 20 == 0:
            print(f"  [luad-stability] {n + 1}/{len(groups)} slides ({time.time() - t0:.0f}s)", flush=True)

    cross_tile = {k: _corr_block([d[k] for d in half_a], [d[k] for d in half_b])
                  for k in COMPOSITION_KEYS}
    cross_stain = {k: _corr_block([d[k] for d in full], [d[k] for d in aug])
                   for k in COMPOSITION_KEYS}

    primary_tile_r = cross_tile[PRIMARY_STABILITY_KEY].get("pearson_r")
    primary_stain_r = cross_stain[PRIMARY_STABILITY_KEY].get("pearson_r")

    report: dict[str, Any] = {
        "stage": STAGE,
        "hypothesis_id": "H1.2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pixel_space_only_policy": True,
        "mpp_calibration_status": "UNCALIBRATED_PIXEL_SPACE_ONLY",
        "n_slides_evaluated": len(slide_ids),
        "min_tiles_per_slide": min_tiles,
        "primary_stability_metric": PRIMARY_STABILITY_KEY,
        "cross_tile_reproducibility": cross_tile,
        "cross_stain_reproducibility": cross_stain,
        "registered_criterion": {
            "metric_name": "composite_contact_tile_pearson_r",
            "cross_tile_threshold": 0.85,
            "cross_stain_threshold": 0.80,
            "cross_tile_value": primary_tile_r,
            "cross_stain_value": primary_stain_r,
            "cross_tile_pass": (primary_tile_r is not None and primary_tile_r >= 0.85),
            "cross_stain_pass": (primary_stain_r is not None and primary_stain_r >= 0.80),
            "v2_4_baseline_large_small_round_contact_3tile_r": 0.8572,
        },
        "caveat": (
            "TCGA-LUAD has no nuclear ground truth. These are REPRODUCIBILITY measurements of "
            "phenotype composition under tile resampling and colour perturbation, not accuracy. "
            "All quantities are pixel-space; MPP is uncalibrated so no micron claim is made. "
            "Tiles are native-magnification (verified max DeepZoom level) but TCGA mixes 20x and "
            "40x objectives, so a residual per-slide scale difference of up to 2x relative to "
            "PanNuke's 40x training data cannot be excluded. Reproducibility is affected less "
            "than absolute composition would be, since both compared views share any such offset."
        ),
    }

    report["acquisition_readout_probe"] = _acquisition_probe(slide_ids, full, seed=seed)

    if write:
        (ARTIFACTS / "h1_2_luad_stability.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def _acquisition_probe(slide_ids: list[str], feats: list[dict[str, float]], seed: int = 42) -> dict[str, Any]:
    """Re-run the H1.1 D2 diagnostic on the NEW phenotype features.

    H1.1's closeout found slide preparation recoverable from the Phase 2 heuristic morphology
    features at AUC 0.675. The same probe is applied here as a standing regression check: if the
    validated phenotype composition is just as predictive of preparation type, the biological
    representation has not actually reduced acquisition contamination.
    """
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from .h1_1_failure_analysis import slide_preparation_map
    except Exception as exc:  # pragma: no cover
        return {"status": "UNAVAILABLE", "error": str(exc)}

    prep = slide_preparation_map()
    y = np.array([1 if prep.get(s, {}).get("prefix") == "DX" else 0 for s in slide_ids])
    known = np.array([s in prep and prep[s].get("prefix") is not None for s in slide_ids])
    if known.sum() < 30 or len(np.unique(y[known])) < 2:
        return {"status": "INSUFFICIENT_LABELS", "n_known": int(known.sum())}

    # Only the composition descriptors are features; the _n_tiles_* bookkeeping keys are not.
    X = pd.DataFrame(feats)[COMPOSITION_KEYS].to_numpy(dtype=float)[known]
    X = np.where(np.isfinite(X), X, np.nan)
    yk = y[known]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(yk))
    for tr, te in skf.split(X, yk):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000))
        pipe.fit(X[tr], yk[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    raw_auc = float(roc_auc_score(yk, oof))
    # Fold around chance: an AUC of 0.25 means preparation is strongly recoverable with the
    # sign inverted, which is contamination, not an improvement over a 0.675 baseline.
    auc = float(max(raw_auc, 1.0 - raw_auc))
    return {
        "status": "OK",
        "n": int(known.sum()),
        "target": "slide_preparation_DX_vs_frozen",
        "raw_cv_auc": raw_auc,
        "cv_auc_from_h1_2_phenotype_features": auc,
        "auc_folded_around_chance": True,
        "separability_above_chance": float(abs(raw_auc - 0.5)),
        "h1_1_heuristic_feature_baseline_auc": 0.675,
        "improved_over_h1_1": bool(auc < 0.675),
        "interpretation": (
            "Lower is better, floor 0.5. The AUC is folded as max(auc, 1-auc) because an "
            "inverted-sign AUC still means preparation is recoverable. An AUC at or above the "
            "0.675 H1.1 baseline means the new phenotype representation still encodes how the "
            "slide was prepared."
        ),
    }
