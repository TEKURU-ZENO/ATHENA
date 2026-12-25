"""ATHENA WS1 Stage 3.1D/3.1E: slide-level reliability (H1.3) and acquisition invariance (H1.4).

Why a correlation was the wrong statistic, and what replaces it
---------------------------------------------------------------
H1.2's stability criterion read a Pearson correlation between two halves of each slide's tiles and
asked it to clear 0.85. It measured 0.4377 and failed. That number was not wrong, but the statistic
was the wrong one for the question, in two ways.

First, a split-half correlation measures the reliability of a HALF, not of the slide mean that is
actually used downstream. A mean over k tiles is more reliable than a mean over k/2, by a known
factor, so a split-half figure systematically understates the quantity of interest. The
Spearman-Brown prophecy formula is the usual correction, and ICC(2,k) is the direct estimate.

Second, and more importantly, the measurement was made on six tiles per slide. Three tiles against
three is a thin basis for a claim about a whole slide. H1.3 raises sampling to 24 tiles per slide --
4,056 tiles over 169 slides, with the original 1,014 preserved as a nested subset so the earlier
result stays reproducible -- and reports ICC(2,k) at the k actually achieved.

ICC(2,k) is computed from a two-way random-effects decomposition: tiles are a random sample of the
tiles that could have been drawn, slides are a random sample of slides, and the question is what
fraction of the variance in slide means is true between-slide signal rather than tile-to-tile noise.
Reporting it at the achieved k, rather than at some hoped-for k, is what keeps it honest.

H1.4 asks a narrower question than H1.1 did
--------------------------------------------
H1.1 claimed that stain-invariant representations would transport SURVIVAL signal across cohorts.
It failed, and the closeout established why: preparation route does not explain the hematoxylin
shift (eta^2 = 0.008, p = 0.262) while tissue source site does (eta^2 = 0.216, p = 0.026), and
normalisation itself perturbs nucleus counts by 7-10%.

H1.4 therefore claims only what the closeout supports: that the phenotype representation itself is
acquisition-invariant. It makes NO survival claim. The permutation null is included because an
AUC near 0.5 is only evidence of invariance if the estimator would have detected separation had it
been present; without the null, an uninformative probe and an invariant representation look alike.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

STAGE_H13 = "3.1D-P3-105-RELIABILITY"
STAGE_H14 = "3.1E-P3-107-INVARIANCE"

ICC_THRESHOLD = 0.85
CROSS_STAIN_THRESHOLD = 0.80
ACQUISITION_AUC_MAX = 0.60


def icc_2k(values_by_slide: list[list[float]]) -> dict[str, Any]:
    """ICC(2,k): reliability of the MEAN of k tiles, by two-way random-effects decomposition.

    Slides are rows, tiles within a slide are the k repeated measurements. Unbalanced designs are
    handled by using the harmonic mean of the per-slide tile counts for k, which is the standard
    adjustment and is reported so the reader can see what k the figure refers to.

    Returns ICC(2,1) as well, because the single-tile figure is what a six-tile study was really
    reporting and the two numbers together show how much of H1.2's failure was sampling depth.
    """
    # Drop non-finite tile values BEFORE the variance decomposition. A tile containing no
    # neoplastic or no inflammatory nucleus has an undefined contact value, and a single NaN
    # propagates through every sum here, which returns ms_between = ms_within = NaN and an ICC of
    # 0.0 that looks like a measured result. A computation failure must not be reportable as a
    # finding, so the filter is applied and the discarded count is reported.
    cleaned, n_dropped = [], 0
    for v in values_by_slide:
        arr = np.asarray(v, dtype=float)
        good = arr[np.isfinite(arr)]
        n_dropped += int(arr.size - good.size)
        cleaned.append(good.tolist())
    values_by_slide = cleaned
    rows = [v for v in values_by_slide if len(v) >= 2]
    n = len(rows)
    if n < 3:
        return {"icc_2k": None, "n_nonfinite_tile_values_dropped": int(n_dropped),
                "reason": f"only {n} slides with >=2 finite tile values"}

    counts = np.array([len(v) for v in rows], dtype=float)
    k_h = float(len(counts) / np.sum(1.0 / counts))  # harmonic mean of tiles per slide
    slide_means = np.array([float(np.mean(v)) for v in rows])
    grand = float(np.mean(np.concatenate([np.asarray(v, dtype=float) for v in rows])))

    # Between-slide mean square, weighted by each slide's own tile count.
    ms_between = float(np.sum(counts * (slide_means - grand) ** 2) / (n - 1))
    # Within-slide (residual) mean square.
    ss_within = float(np.sum([
        np.sum((np.asarray(v, dtype=float) - np.mean(v)) ** 2) for v in rows
    ]))
    df_within = float(np.sum(counts) - n)
    ms_within = ss_within / df_within if df_within > 0 else float("nan")

    if not (np.isfinite(ms_between) and np.isfinite(ms_within)):
        return {"icc_2k": None, "n_slides": int(n),
                "n_nonfinite_tile_values_dropped": int(n_dropped),
                "reason": "variance components are not finite; ICC was NOT computed. This is a "
                          "computation failure, not a reliability of zero."}
    var_slide = max((ms_between - ms_within) / k_h, 0.0)
    icc_1 = var_slide / (var_slide + ms_within) if (var_slide + ms_within) > 0 else 0.0
    icc_k = (var_slide / (var_slide + ms_within / k_h)
             if (var_slide + ms_within / k_h) > 0 else 0.0)

    # Spearman-Brown projection from the single-tile figure, as a cross-check on ICC(2,k).
    sb = (k_h * icc_1) / (1.0 + (k_h - 1.0) * icc_1) if icc_1 > 0 else 0.0

    return {
        "icc_2k": float(icc_k),
        "icc_21_single_tile": float(icc_1),
        "spearman_brown_check": float(sb),
        "k_harmonic_mean": k_h,
        "n_slides": int(n),
        "n_nonfinite_tile_values_dropped": int(n_dropped),
        "ms_between": ms_between,
        "ms_within": ms_within,
        "variance_between_slides": float(var_slide),
        "note": (
            "ICC(2,k) is the reliability of the k-tile slide MEAN, which is the quantity used "
            "downstream. ICC(2,1) is the reliability of a single tile. A split-half correlation, "
            "as H1.2 used, estimates neither: it reports the reliability of a half."
        ),
    }


def permutation_null_auc(features: np.ndarray, labels: np.ndarray, n_perm: int = 400,
                         seed: int = 42) -> dict[str, Any]:
    """Observed probe AUC against a label-permutation null.

    An AUC near 0.5 only demonstrates invariance if the same probe WOULD have found separation had
    it existed. The null distribution here is the probe's AUC under permuted labels; the margin is
    how far the observed AUC sits below the null's upper tail. A non-negative margin means the
    observed separation is no greater than chance for this probe on this data.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    def _cv_auc(y: np.ndarray, rs: int) -> float:
        if len(np.unique(y)) < 2 or min(np.bincount(y)) < 3:
            return float("nan")
        skf = StratifiedKFold(n_splits=min(5, int(min(np.bincount(y)))), shuffle=True,
                              random_state=rs)
        preds = np.zeros(len(y))
        for tr, te in skf.split(features, y):
            sc = StandardScaler().fit(features[tr])
            m = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(features[tr]), y[tr])
            preds[te] = m.predict_proba(sc.transform(features[te]))[:, 1]
        auc = float(roc_auc_score(y, preds))
        # Fold around chance: a probe that separates in reverse is still separating.
        return max(auc, 1.0 - auc)

    observed = _cv_auc(labels.astype(int), 0)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        a = _cv_auc(rng.permutation(labels.astype(int)), 0)
        if np.isfinite(a):
            null.append(a)
    null_arr = np.asarray(null) if null else np.array([0.5])
    p95 = float(np.quantile(null_arr, 0.95))

    return {
        "observed_auc": observed,
        "null_mean": float(np.mean(null_arr)),
        "null_p95": p95,
        "n_permutations": int(len(null_arr)),
        "separation_margin": float(p95 - observed),
        "p_value": float(np.mean(null_arr >= observed)) if null else None,
        "note": (
            "separation_margin = null 95th percentile - observed AUC. Non-negative means the "
            "observed separation does not exceed what label permutation produces by chance."
        ),
    }


def summarise_h1_3_reliability(per_slide_contact: dict[str, list[float]],
                               cross_stain_r: float | None) -> dict[str, Any]:
    """Assemble the H1.3 reliability gate from per-slide tile measurements."""
    icc = icc_2k(list(per_slide_contact.values()))
    gate = {
        "slide_mean_contact_icc_k": icc.get("icc_2k"),
        "icc_threshold": ICC_THRESHOLD,
        "icc_passes": bool(icc.get("icc_2k") is not None and icc["icc_2k"] >= ICC_THRESHOLD),
        "cross_stain_contact_pearson_r": cross_stain_r,
        "cross_stain_threshold": CROSS_STAIN_THRESHOLD,
        "cross_stain_passes": bool(cross_stain_r is not None
                                   and cross_stain_r >= CROSS_STAIN_THRESHOLD),
        "h1_2_split_half_r_for_contrast": 0.4377,
    }
    return {"icc": icc, "gate": gate}


def run_h1_3_stability(min_tiles: int = 8, seed: int = 42, max_slides: int | None = None,
                       write: bool = True) -> dict[str, Any]:
    """Score every tile individually, then report slide-mean reliability and stain reproducibility.

    H1.2's analysis scored two HALVES per slide and correlated them. Per-tile scoring is needed
    here because ICC(2,k) decomposes variance between slides against variance between tiles within
    a slide, which a half-mean has already averaged away.
    """
    import time

    import torch

    from .h1_2_experiment import TrainConfig
    from .h1_2_luad_stability import (
        COMPOSITION_KEYS,
        PRIMARY_STABILITY_KEY,
        _acquisition_probe,
        _corr_block,
        _score_tiles,
        _tile_index,
    )
    from .phenotype_model import build_model

    frozen_path = ARTIFACTS / "h1_3_frozen_config.json"
    if not frozen_path.exists():
        raise FileNotFoundError("freeze the H1.3 configuration before the stability analysis")
    frozen = json.loads(frozen_path.read_text())
    cfg = TrainConfig(**frozen["config"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.arch, width=cfg.width, pretrained=False).to(device)
    state = torch.load(ARTIFACTS / "h1_3_phenotype_unet.pt", map_location=device,
                       weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    idx = _tile_index()
    groups = [(sid, sorted(g["path"].tolist())) for sid, g in idx.groupby("submitter_id")
              if len(g) >= min_tiles]
    if max_slides is not None:
        groups = groups[:max_slides]

    per_slide_tiles: dict[str, list[float]] = {}
    full: list[dict[str, float]] = []
    aug: list[dict[str, float]] = []
    slide_ids: list[str] = []
    t0 = time.time()

    for n, (sid, paths) in enumerate(groups):
        tile_vals: list[float] = []
        for pth in paths:
            f = _score_tiles(model, [pth], device, cfg)
            if f is not None:
                tile_vals.append(float(f[PRIMARY_STABILITY_KEY]))
        if len(tile_vals) < 2:
            continue
        ff = _score_tiles(model, paths, device, cfg)
        fg = _score_tiles(model, paths, device, cfg, stain_aug=True, seed=seed)
        if ff is None or fg is None:
            continue
        per_slide_tiles[sid] = tile_vals
        full.append(ff)
        aug.append(fg)
        slide_ids.append(sid)
        if (n + 1) % 20 == 0:
            print(f"  [h1.3-stability] {n + 1}/{len(groups)} slides "
                  f"({time.time() - t0:.0f}s)", flush=True)

    cross_stain = {k: _corr_block([d[k] for d in full], [d[k] for d in aug])
                   for k in COMPOSITION_KEYS}
    stain_r = cross_stain[PRIMARY_STABILITY_KEY].get("pearson_r")

    summary = summarise_h1_3_reliability(per_slide_tiles, stain_r)
    probe = _acquisition_probe(slide_ids, full, seed=seed)

    report = {
        "stage": STAGE_H13,
        "hypothesis_id": "H1.3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_slides_evaluated": len(slide_ids),
        "n_tiles_scored": int(sum(len(v) for v in per_slide_tiles.values())),
        "min_tiles_per_slide": min_tiles,
        "primary_stability_metric": PRIMARY_STABILITY_KEY,
        "reliability": summary["icc"],
        "cross_stain_reproducibility": cross_stain,
        "h1_3_reliability_gate": summary["gate"],
        "acquisition_readout_probe": probe,
        # Persisted so H1.4 can put a permutation null behind the same probe without rescoring.
        "slide_ids": slide_ids,
        "per_slide_composition": full,
        "pixel_space_only_policy": True,
        "mpp_calibration_status": "UNCALIBRATED_PIXEL_SPACE_ONLY",
        "caveat": (
            "TCGA-LUAD carries no nuclear ground truth, so these are REPRODUCIBILITY measurements "
            "of phenotype composition under tile resampling and colour perturbation, never "
            "accuracy. All quantities are pixel-space and no micron claim is made."
        ),
    }
    if write:
        (ARTIFACTS / "h1_3_stability.json").write_text(json.dumps(report, indent=2, default=float))
    return report
