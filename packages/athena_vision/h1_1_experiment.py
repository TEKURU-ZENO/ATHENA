"""Stage 3.1B (H1.1): Paired Stain-Invariant Histopathology Experiment Runner (A0-A5).

Implements:
  - P3-102C: Paired, patient-level runner across A0..A5 on frozen `ws1_patient_partitions.json`.
  - P3-102D: Cross-stain representation consistency (KS, Wasserstein-1, perturbation cosine similarity)
             and tissue morphology preservation metrics.
  - P3-102E: Stratification by slide preparation prefix (DX FFPE vs BS/TS Frozen) and TSS R^2 variance.
  - P3-102F/G/H: Strict validation-first configuration freeze (`run_h1_1_validation`) followed by
                 single locked test & bidirectional cross-stain evaluation (`run_h1_1_locked_test`).
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import ks_2samp, wasserstein_distance

from athena_contracts import ProvenanceOrigin
from athena_core import (
    CoxRidge,
    bootstrap_ci,
    concordance_index,
    integrated_brier_score,
    paired_bootstrap_difference,
    uno_c_index,
)
from athena_data import patient_folds
from athena_registry import prepare_registered_run, save_run_manifest
from athena_vision import (
    PATHOLOGY_FEATURES,
    classify,
    delaunay_edges,
    graph_features,
    nuclei_table,
    segment_nuclei,
)
from athena_vision.stain_invariance import (
    ReferenceTemplate,
    augment_stain_hed,
    fit_training_reference_template,
    normalize_tile_macenko,
    normalize_tile_vahadane,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"

ARMS = ("A0", "A1", "A2", "A3", "A4", "A5")
ARM_DESCRIPTIONS = {
    "A0": "Original RGB (unnormalized baseline)",
    "A1": "Macenko stain normalization",
    "A2": "Vahadane sparse-NMF stain normalization",
    "A3": "Deterministic HED stain augmentation (multi-view pooled)",
    "A4": "Macenko normalization + deterministic HED stain augmentation",
    "A5": "Vahadane normalization + deterministic HED stain augmentation",
}
COX_PENALTIES = (0.5, 2.0, 8.0, 25.0)
N_AUG_VIEWS = 2


def _load_ws1_inputs() -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Load frozen P3-101 partitions, tile records per patient, and DX/BS/TS slide preparation codes."""
    parts = json.loads((MANIFESTS / "ws1_patient_partitions.json").read_text(encoding="utf-8"))
    part_df = pd.DataFrame(parts["patients"])

    cohort_df = pd.read_csv(PROCESSED / "harmonized_real_oncology_cohort.csv")
    merged = part_df.merge(
        cohort_df[["patient_key", "os_time_days", "age_years", "sex", "stage_numeric", "pack_years"]],
        on="patient_key",
        how="left",
        validate="one_to_one",
    )

    tiles = [r for r in json.loads((MANIFESTS / "wsi_fullres_tiles_manifest.json").read_text(encoding="utf-8")) if "error" not in r]
    tiles_by_sub: dict[str, list[dict[str, Any]]] = {}
    for t in tiles:
        tiles_by_sub.setdefault(str(t["submitter_id"]), []).append(t)

    gdc_raw = json.loads((RAW / "gdc_wsi_slide_metadata.json").read_text(encoding="utf-8"))
    gdc_slides = next(iter(gdc_raw.values())) if isinstance(gdc_raw, dict) else gdc_raw
    by_fid = {str(s.get("file_id")): s for s in gdc_slides}
    prep_by_sub: dict[str, str] = {}
    for sub_id, tlist in tiles_by_sub.items():
        fid = str(tlist[0]["file_id"])
        fname = str(by_fid.get(fid, {}).get("file_name") or "")
        part = fname.split(".")[0].split("-")[-1] if fname else ""
        pref = part[:2] if len(part) >= 2 else "UNK"
        prep_by_sub[sub_id] = pref

    merged["prep_prefix"] = merged["submitter_id"].map(lambda s: prep_by_sub.get(str(s), "UNK"))
    return merged, tiles_by_sub, prep_by_sub


def _process_single_tile_views(task: dict[str, Any]) -> dict[str, Any]:
    """Worker computing raw, normalized, and augmented nuclei tables + failure metadata for one tile."""
    tile_path = ROOT / task["tile_path"]
    rgb = np.asarray(Image.open(tile_path).convert("RGB"))

    ref_m_dict = task["ref_macenko"]
    ref_v_dict = task["ref_vahadane"]
    ref_m = ReferenceTemplate(
        method="macenko",
        template_id=ref_m_dict["template_id"],
        stain_matrix=np.asarray(ref_m_dict["stain_matrix"], dtype=np.float64),
        max_concentrations=np.asarray(ref_m_dict["max_concentrations"], dtype=np.float64),
        source_patient_keys=[],
        source_tile_paths=[],
        template_sha256=ref_m_dict["template_sha256"],
    )
    ref_v = ReferenceTemplate(
        method="vahadane",
        template_id=ref_v_dict["template_id"],
        stain_matrix=np.asarray(ref_v_dict["stain_matrix"], dtype=np.float64),
        max_concentrations=np.asarray(ref_v_dict["max_concentrations"], dtype=np.float64),
        source_patient_keys=[],
        source_tile_paths=[],
        template_sha256=ref_v_dict["template_sha256"],
    )

    nm = normalize_tile_macenko(rgb, ref_m)
    nv = normalize_tile_vahadane(rgb, ref_v, seed=int(task["seed"]))
    seed = int(task["seed"])
    tkey = str(task["tile_path"])

    def _extract(img: np.ndarray) -> dict[str, Any]:
        labels, hema, tf = segment_nuclei(img, stain_normalize=False)
        df_n = nuclei_table(labels, hema, fast_solidity=True)
        return {
            "df": df_n,
            "tissue_px": float(tf * img.shape[0] * img.shape[1]),
            "tissue_fraction": float(tf),
        }

    # Base views: raw (A0), macenko (A1), vahadane (A2)
    modes = task.get("modes", ("raw", "macenko", "vahadane"))
    n_aug = int(task.get("n_aug", N_AUG_VIEWS))
    base_imgs = {"raw": rgb, "macenko": nm.image, "vahadane": nv.image}
    views: dict[str, list[dict[str, Any]]] = {}
    for mode in modes:
        img_base = base_imgs[mode]
        mode_views = [_extract(img_base)]
        for aug_i in range(n_aug):
            aug_img = augment_stain_hed(img_base, tile_key=f"{tkey}:{mode}", aug_idx=aug_i, seed=seed)
            mode_views.append(_extract(aug_img))
        views[mode] = mode_views

    return {
        "patient_key": task["patient_key"],
        "submitter_id": task["submitter_id"],
        "tile_path": tkey,
        "macenko_succeeded": nm.succeeded,
        "macenko_failure_reason": nm.failure_reason,
        "vahadane_succeeded": nv.succeeded,
        "vahadane_failure_reason": nv.failure_reason,
        "views": views,
    }


def _aggregate_patient_arm_features(
    patient_tiles: list[dict[str, Any]],
    mode: str,
    use_augmentation: bool,
) -> dict[str, float] | None:
    """Aggregate valid tiles (optionally pooled across augmentation views) at the patient level."""
    segs: list[tuple[pd.DataFrame, float]] = []
    tissue_fracs: list[float] = []
    for rec in patient_tiles:
        view_list = rec["views"][mode] if use_augmentation else [rec["views"][mode][0]]
        for v in view_list:
            df_t = v["df"]
            if len(df_t) >= 10:
                segs.append((df_t, v["tissue_px"]))
                tissue_fracs.append(v["tissue_fraction"])

    if not segs:
        return None

    med_area = float(np.median(np.concatenate([d["area_px"].to_numpy() for d, _ in segs])))
    feats_list, weights = [], []
    for d, t_px in segs:
        cls = classify(d, med_area)
        edges = delaunay_edges(d[["x", "y"]].to_numpy())
        feats_list.append(graph_features(d, cls, edges, t_px, med_area))
        weights.append(len(d))

    df_s = pd.DataFrame(feats_list)
    w = np.asarray(weights, dtype=np.float64)
    out: dict[str, float] = {}
    for col in PATHOLOGY_FEATURES:
        arr = df_s[col].to_numpy(dtype=np.float64)
        mask = ~np.isnan(arr)
        out[col] = float(np.sum(arr[mask] * w[mask]) / max(w[mask].sum(), 1.0)) if mask.any() else float("nan")
    out["_n_nuclei_mean"] = float(df_s["n_nuclei"].mean())
    out["_median_area_px"] = med_area
    out["_tissue_fraction_mean"] = float(np.mean(tissue_fracs))
    return out


def _fit_and_eval_cox(
    X_train_raw: np.ndarray,
    t_train: np.ndarray,
    e_train: np.ndarray,
    X_eval_raw: np.ndarray,
    t_eval: np.ndarray,
    e_eval: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit CoxRidge with inner-CV L2 selection strictly on training rows and evaluate once."""
    from athena_multimodal import FoldImputerScaler

    scaler = FoldImputerScaler().fit(X_train_raw)
    X_tr = scaler.transform(X_train_raw).astype(np.float64)
    X_ev = scaler.transform(X_eval_raw).astype(np.float64)

    # Patient-level inner CV inside training split
    tr_df = pd.DataFrame({"patient_key": [f"P{i}" for i in range(len(t_train))], "os_event": e_train})
    inner_folds = patient_folds(tr_df, k=3, seed=seed + 11)
    best_pen, best_nll = COX_PENALTIES[0], float("inf")
    for pen in COX_PENALTIES:
        fold_nlls = []
        for ifold in range(3):
            itr = inner_folds != ifold
            iva = inner_folds == ifold
            if e_train[itr].sum() < 2 or e_train[iva].sum() < 1:
                continue
            m = CoxRidge(penalty=pen).fit(X_tr[itr], t_train[itr], e_train[itr])
            nll_f = m.partial_nll(X_tr[iva], t_train[iva], e_train[iva])
            if np.isfinite(nll_f):
                fold_nlls.append(nll_f)
        if fold_nlls:
            mean_nll = float(np.mean(fold_nlls))
            if mean_nll < best_nll:
                best_nll, best_pen = mean_nll, pen

    model = CoxRidge(penalty=best_pen).fit(X_tr, t_train, e_train)
    risk_ev = model.predict_risk(X_ev)

    c_val = concordance_index(t_eval, risk_ev, e_eval)
    ci_lo, ci_hi = bootstrap_ci(
        lambda idx: concordance_index(t_eval[idx], risk_ev[idx], e_eval[idx]),
        len(t_eval),
        n_boot=1000,
        seed=seed,
    )
    uno_c = uno_c_index(t_eval, risk_ev, e_eval)
    uno_lo, uno_hi = bootstrap_ci(
        lambda idx: uno_c_index(t_eval[idx], risk_ev[idx], e_eval[idx]),
        len(t_eval),
        n_boot=500,
        seed=seed,
    )
    times = np.unique(t_eval[e_eval == 1])
    if len(times) >= 3:
        grid = np.linspace(float(np.quantile(times, 0.10)), float(np.quantile(times, 0.85)), 20)
        surv_ev = model.predict_survival(X_ev, grid)
        ibs_res = integrated_brier_score(t_eval, e_eval, surv_ev, grid)
        ibs = float(ibs_res["integrated_brier_score"])
        ibs_null = float(ibs_res["integrated_brier_km_null"])
    else:
        ibs, ibs_null = float("nan"), float("nan")

    return {
        "n_train": int(len(t_train)),
        "n_eval": int(len(t_eval)),
        "events_eval": int(e_eval.sum()),
        "selected_penalty": best_pen,
        "c_index": round(float(c_val), 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "uno_c_index": round(float(uno_c), 4),
        "uno_ci95": [round(uno_lo, 4), round(uno_hi, 4)],
        "integrated_brier_score": None if not np.isfinite(ibs) else round(float(ibs), 4),
        "integrated_brier_km_null": None if not np.isfinite(ibs_null) else round(float(ibs_null), 4),
        "risk_eval": risk_ev,
    }


def compute_arm_representation_metrics(
    arm_df: pd.DataFrame,
    a0_df: pd.DataFrame,
    patient_tiles_by_pk: dict[str, list[dict[str, Any]]],
    arm: str,
) -> dict[str, Any]:
    """Compute cross-stain invariance, TSS variance R^2, perturbation cosine, and morphology preservation."""
    X_arm = arm_df[PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)
    X_a0 = a0_df[PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)
    is_light = (arm_df["h1_1_stain_batch"] == "light_hematoxylin").to_numpy()
    is_dark = ~is_light

    # Standardize per feature across patients for scale-free cross-stain distribution distances
    ks_stats, w1_dists, tss_r2_vals = [], [], []
    tss_series = arm_df["tss_code"].to_numpy()
    hema_corr_vals = []
    hema_vec = a0_df["hematoxylin_mean"].to_numpy(dtype=np.float64)

    for j, col in enumerate(PATHOLOGY_FEATURES):
        vals = X_arm[:, j]
        valid = np.isfinite(vals)
        if valid.sum() < 10:
            continue
        mu, sd = float(np.mean(vals[valid])), float(np.std(vals[valid]))
        sd = max(sd, 1e-6)
        z = (vals - mu) / sd
        zl = z[valid & is_light]
        zd = z[valid & is_dark]
        if len(zl) >= 5 and len(zd) >= 5:
            ks_stats.append(float(ks_2samp(zl, zd).statistic))
            w1_dists.append(float(wasserstein_distance(zl, zd)))

        # TSS variance fraction (ANOVA eta-squared)
        tss_v = tss_series[valid]
        zv = z[valid]
        ss_tot = float(np.sum((zv - zv.mean()) ** 2))
        if ss_tot > 1e-9:
            ss_between = 0.0
            for code in np.unique(tss_v):
                g = zv[tss_v == code]
                ss_between += len(g) * float((g.mean() - zv.mean()) ** 2)
            tss_r2_vals.append(ss_between / ss_tot)

        if col != "hematoxylin_mean":
            c = np.corrcoef(vals[valid], hema_vec[valid])[0, 1]
            if np.isfinite(c):
                hema_corr_vals.append(abs(float(c)))

    # Perturbation consistency: base view vs stain-augmented view features across patients
    mode = {"A0": "raw", "A1": "macenko", "A2": "vahadane", "A3": "raw", "A4": "macenko", "A5": "vahadane"}[arm]
    cos_sims = []
    valid_rows = arm_df[PATHOLOGY_FEATURES].notna().all(axis=1).to_numpy()
    col_mu = np.nanmean(X_arm, axis=0)
    col_sd = np.maximum(np.nanstd(X_arm, axis=0), 1e-6)
    for pk in arm_df.loc[valid_rows, "patient_key"]:
        tiles = patient_tiles_by_pk.get(pk, [])
        if not tiles:
            continue
        f_base = _aggregate_patient_arm_features(tiles, mode, use_augmentation=False)
        f_aug = _aggregate_patient_arm_features(tiles, mode, use_augmentation=True)
        if f_base is None or f_aug is None:
            continue
        v1 = (np.array([f_base[c] for c in PATHOLOGY_FEATURES]) - col_mu) / col_sd
        v2 = (np.array([f_aug[c] for c in PATHOLOGY_FEATURES]) - col_mu) / col_sd
        if np.all(np.isfinite(v1)) and np.all(np.isfinite(v2)):
            cos = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-8))
            cos_sims.append(cos)

    # Morphology preservation vs A0
    n_ratio = float(np.nanmean(arm_df["_n_nuclei_mean"] / np.maximum(a0_df["_n_nuclei_mean"], 1.0)))
    area_ratio = float(np.nanmean(arm_df["_median_area_px"] / np.maximum(a0_df["_median_area_px"], 1.0)))
    tf_diff = float(np.nanmean(np.abs(arm_df["_tissue_fraction_mean"] - a0_df["_tissue_fraction_mean"])))

    return {
        "mean_cross_stain_ks": round(float(np.mean(ks_stats)), 4) if ks_stats else None,
        "mean_cross_stain_w1": round(float(np.mean(w1_dists)), 4) if w1_dists else None,
        "mean_tss_variance_fraction": round(float(np.mean(tss_r2_vals)), 4) if tss_r2_vals else None,
        "max_tss_variance_fraction": round(float(np.max(tss_r2_vals)), 4) if tss_r2_vals else None,
        "mean_abs_corr_with_raw_hematoxylin": round(float(np.mean(hema_corr_vals)), 4) if hema_corr_vals else None,
        "perturbation_cosine_similarity_mean": round(float(np.mean(cos_sims)), 4) if cos_sims else None,
        "morphology_preservation": {
            "nuclei_count_ratio_vs_A0": round(n_ratio, 4),
            "median_area_ratio_vs_A0": round(area_ratio, 4),
            "tissue_fraction_abs_diff_vs_A0": round(tf_diff, 4),
        },
    }


def extract_all_arm_features(
    patient_df: pd.DataFrame,
    tiles_by_sub: dict[str, list[dict[str, Any]]],
    *,
    ref_macenko: ReferenceTemplate,
    ref_vahadane: ReferenceTemplate,
    seed: int = 42,
    n_workers: int | None = None,
    include_augmentations: bool = True,
    modes: tuple[str, ...] = ("raw", "macenko", "vahadane"),
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Extract aligned tile & patient features for A0-A5 and record every normalization failure."""
    ref_m_dict = ref_macenko.to_dict()
    ref_v_dict = ref_vahadane.to_dict()
    n_aug = N_AUG_VIEWS if include_augmentations else 0
    cache_key = f"{ref_m_dict['template_sha256'][:10]}_{ref_v_dict['template_sha256'][:10]}_s{seed}_m{'_'.join(modes)}_a{n_aug}"
    cache_path = PROCESSED / f"ws1_h1_1_tile_cache_{cache_key}.pkl"

    import pickle
    cached_by_path: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cached_by_path = pickle.loads(cache_path.read_bytes())
        except Exception:
            cached_by_path = {}

    tasks = []
    tile_results: list[dict[str, Any]] = []
    for _, row in patient_df.iterrows():
        pk = str(row["patient_key"])
        sub = str(row["submitter_id"])
        for t in tiles_by_sub.get(sub, []):
            tp = str(t["tile_path"])
            if tp in cached_by_path:
                tile_results.append(cached_by_path[tp])
            else:
                tasks.append({
                    "patient_key": pk,
                    "submitter_id": sub,
                    "tile_path": tp,
                    "ref_macenko": ref_m_dict,
                    "ref_vahadane": ref_v_dict,
                    "seed": seed,
                    "modes": modes,
                    "n_aug": n_aug,
                })

    if tile_results and tasks:
        print(f"  [H1.1] loaded {len(tile_results)} cached tiles; processing {len(tasks)} remaining tiles", flush=True)
    elif tile_results and not tasks:
        print(f"  [H1.1] loaded all {len(tile_results)} tiles from cache ({cache_path.name})", flush=True)

    workers = n_workers or max(1, min((os.cpu_count() or 4), 6))
    if tasks:
        if workers > 1 and len(tasks) >= 12:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for idx, res in enumerate(pool.map(_process_single_tile_views, tasks, chunksize=8), 1):
                    tile_results.append(res)
                    cached_by_path[res["tile_path"]] = res
                    if idx % 100 == 0 or idx == len(tasks):
                        print(f"  [H1.1] processed {idx}/{len(tasks)} tiles (modes={list(modes)}, n_aug={n_aug})", flush=True)
        else:
            for idx, tk in enumerate(tasks, 1):
                res = _process_single_tile_views(tk)
                tile_results.append(res)
                cached_by_path[res["tile_path"]] = res
                if idx % 100 == 0 or idx == len(tasks):
                    print(f"  [H1.1] processed {idx}/{len(tasks)} tiles (modes={list(modes)}, n_aug={n_aug})", flush=True)
        if len(cached_by_path) >= 100:
            cache_path.write_bytes(pickle.dumps(cached_by_path))

    patient_tiles_by_pk: dict[str, list[dict[str, Any]]] = {}
    failure_log: list[dict[str, Any]] = []
    prep_map = dict(zip(patient_df["patient_key"], patient_df["prep_prefix"]))
    m_fail_reasons: collections.Counter[str] = collections.Counter()
    v_fail_reasons: collections.Counter[str] = collections.Counter()

    for res in tile_results:
        pk = res["patient_key"]
        patient_tiles_by_pk.setdefault(pk, []).append(res)
        if not res["macenko_succeeded"]:
            reason = str(res["macenko_failure_reason"])
            m_fail_reasons[reason] += 1
            failure_log.append({"tile_path": res["tile_path"], "patient_key": pk, "prep": prep_map.get(pk), "method": "macenko", "reason": reason})
        if not res["vahadane_succeeded"]:
            reason = str(res["vahadane_failure_reason"])
            v_fail_reasons[reason] += 1
            failure_log.append({"tile_path": res["tile_path"], "patient_key": pk, "prep": prep_map.get(pk), "method": "vahadane", "reason": reason})

    arm_dfs: dict[str, pd.DataFrame] = {}
    arm_specs = {
        "A0": ("raw", False),
        "A1": ("macenko", False),
        "A2": ("vahadane", False),
        "A3": ("raw", True),
        "A4": ("macenko", True),
        "A5": ("vahadane", True),
    }
    for arm, (mode, aug_flag) in arm_specs.items():
        if mode not in modes or (aug_flag and not include_augmentations):
            continue
        rows = []
        for _, prow in patient_df.iterrows():
            pk = str(prow["patient_key"])
            feats = _aggregate_patient_arm_features(patient_tiles_by_pk.get(pk, []), mode, use_augmentation=aug_flag)
            rec = prow.to_dict()
            if feats is None:
                for col in PATHOLOGY_FEATURES:
                    rec[col] = float("nan")
                rec["_n_nuclei_mean"] = 0.0
                rec["_median_area_px"] = float("nan")
                rec["_tissue_fraction_mean"] = 0.0
            else:
                rec.update(feats)
            rows.append(rec)
        arm_dfs[arm] = pd.DataFrame(rows)

    failure_summary = {
        "total_tiles_processed": len(tile_results),
        "macenko_failures": int(sum(m_fail_reasons.values())),
        "macenko_failure_rate": round(sum(m_fail_reasons.values()) / max(len(tile_results), 1), 5),
        "macenko_failure_reasons": dict(m_fail_reasons),
        "vahadane_failures": int(sum(v_fail_reasons.values())),
        "vahadane_failure_rate": round(sum(v_fail_reasons.values()) / max(len(tile_results), 1), 5),
        "vahadane_failure_reasons": dict(v_fail_reasons),
        "failure_records_sample": failure_log[:50],
    }
    return arm_dfs, patient_tiles_by_pk, failure_summary


def _evaluate_arm_suite(
    arm_dfs: dict[str, pd.DataFrame],
    patient_tiles_by_pk: dict[str, list[dict[str, Any]]],
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    *,
    cross_stain_mask: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired patient-level validation or locked test + cross-stain transfer + DX/BS/TS stratification."""
    from athena_multimodal import FoldImputerScaler, extract_raw_clinical_matrix

    a0_df = arm_dfs["A0"]
    results: dict[str, Any] = {}
    risks_eval: dict[str, np.ndarray] = {}
    risks_cross_ld: dict[str, np.ndarray] = {}
    risks_cross_dl: dict[str, np.ndarray] = {}

    df_tr = a0_df[train_mask].reset_index(drop=True)
    df_ev = a0_df[eval_mask].reset_index(drop=True)
    X_clin_tr, _ = extract_raw_clinical_matrix(df_tr)
    X_clin_ev, _ = extract_raw_clinical_matrix(df_ev)
    t_tr, e_tr = df_tr["os_time_days"].to_numpy(float), df_tr["os_event"].to_numpy(int)
    t_ev, e_ev = df_ev["os_time_days"].to_numpy(float), df_ev["os_event"].to_numpy(int)

    clin_eval = _fit_and_eval_cox(X_clin_tr, t_tr, e_tr, X_clin_ev, t_ev, e_ev, seed=seed)

    # Cross-stain indices (strictly within cross_stain_mask so validation never touches locked test)
    df_cs_base = a0_df[cross_stain_mask].reset_index(drop=True)
    is_light_cs = (df_cs_base["h1_1_stain_batch"] == "light_hematoxylin").to_numpy()
    is_dark_cs = ~is_light_cs
    t_cs = df_cs_base["os_time_days"].to_numpy(float)
    e_cs = df_cs_base["os_event"].to_numpy(int)

    for arm in ARMS:
        adf = arm_dfs[arm]
        X_wsi_tr = adf.loc[train_mask, PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)
        X_wsi_ev = adf.loc[eval_mask, PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)

        wsi_only = _fit_and_eval_cox(X_wsi_tr, t_tr, e_tr, X_wsi_ev, t_ev, e_ev, seed=seed)
        wsi_plus_clin = _fit_and_eval_cox(
            np.hstack([X_clin_tr, X_wsi_tr]), t_tr, e_tr, np.hstack([X_clin_ev, X_wsi_ev]), t_ev, e_ev, seed=seed
        )
        risks_eval[arm] = wsi_only["risk_eval"]

        # Bidirectional cross-stain transfer within cross_stain_mask
        X_cs = adf.loc[cross_stain_mask, PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)
        ld = _fit_and_eval_cox(X_cs[is_light_cs], t_cs[is_light_cs], e_cs[is_light_cs], X_cs[is_dark_cs], t_cs[is_dark_cs], e_cs[is_dark_cs], seed=seed)
        dl = _fit_and_eval_cox(X_cs[is_dark_cs], t_cs[is_dark_cs], e_cs[is_dark_cs], X_cs[is_light_cs], t_cs[is_light_cs], e_cs[is_light_cs], seed=seed)
        risks_cross_ld[arm] = ld["risk_eval"]
        risks_cross_dl[arm] = dl["risk_eval"]
        mean_cs_c = round(0.5 * (ld["c_index"] + dl["c_index"]), 4)

        # Stratified evaluation by preparation prefix (DX, BS, TS) using cross-stain OOF predictions
        oof_cs_risk = np.zeros(len(df_cs_base), dtype=np.float64)
        oof_cs_risk[is_dark_cs] = ld["risk_eval"]
        oof_cs_risk[is_light_cs] = dl["risk_eval"]
        prep_metrics: dict[str, Any] = {}
        for pref in ("DX", "BS", "TS"):
            pmask = (df_cs_base["prep_prefix"] == pref).to_numpy()
            n_p = int(pmask.sum())
            ev_p = int(e_cs[pmask].sum())
            if n_p >= 10 and ev_p >= 3:
                t_p, e_p, r_p = t_cs[pmask], e_cs[pmask], oof_cs_risk[pmask]
                c_p = concordance_index(t_p, r_p, e_p)
                lo_p, hi_p = bootstrap_ci(
                    lambda idx, tp=t_p, rp=r_p, ep=e_p: concordance_index(tp[idx], rp[idx], ep[idx]),
                    len(t_p),
                    n_boot=600,
                    seed=seed,
                )
                prep_metrics[pref] = {"n": n_p, "events": ev_p, "c_index": round(c_p, 4), "ci95": [round(lo_p, 4), round(hi_p, 4)]}
            else:
                prep_metrics[pref] = {"n": n_p, "events": ev_p, "c_index": None, "note": "Insufficient events for C-index"}

        repr_metrics = compute_arm_representation_metrics(
            adf.loc[cross_stain_mask].reset_index(drop=True),
            a0_df.loc[cross_stain_mask].reset_index(drop=True),
            patient_tiles_by_pk,
            arm,
        )

        # Strip raw arrays before serializing
        for d in (wsi_only, wsi_plus_clin, ld, dl):
            d.pop("risk_eval", None)

        results[arm] = {
            "description": ARM_DESCRIPTIONS[arm],
            "wsi_only_eval_split": wsi_only,
            "wsi_plus_clinical_eval_split": wsi_plus_clin,
            "cross_stain_light_to_dark": ld,
            "cross_stain_dark_to_light": dl,
            "mean_cross_stain_c_index": mean_cs_c,
            "preparation_stratified_cross_stain": prep_metrics,
            "representation_and_morphology": repr_metrics,
        }

    # Paired bootstrap deltas vs A0 (patient-level uncertainty)
    paired_vs_a0: dict[str, Any] = {}
    t_ld, e_ld = t_cs[is_dark_cs], e_cs[is_dark_cs]
    t_dl, e_dl = t_cs[is_light_cs], e_cs[is_light_cs]
    for arm in ARMS[1:]:
        ra_ev, rb_ev = risks_eval[arm], risks_eval["A0"]
        diff_eval = paired_bootstrap_difference(
            lambda idx, ra=ra_ev: concordance_index(t_ev[idx], ra[idx], e_ev[idx]),
            lambda idx, rb=rb_ev: concordance_index(t_ev[idx], rb[idx], e_ev[idx]),
            len(t_ev),
            n_boot=1000,
            seed=seed,
        )
        ra_ld, rb_ld = risks_cross_ld[arm], risks_cross_ld["A0"]
        diff_ld = paired_bootstrap_difference(
            lambda idx, ra=ra_ld: concordance_index(t_ld[idx], ra[idx], e_ld[idx]),
            lambda idx, rb=rb_ld: concordance_index(t_ld[idx], rb[idx], e_ld[idx]),
            len(t_ld),
            n_boot=1000,
            seed=seed,
        )
        ra_dl, rb_dl = risks_cross_dl[arm], risks_cross_dl["A0"]
        diff_dl = paired_bootstrap_difference(
            lambda idx, ra=ra_dl: concordance_index(t_dl[idx], ra[idx], e_dl[idx]),
            lambda idx, rb=rb_dl: concordance_index(t_dl[idx], rb[idx], e_dl[idx]),
            len(t_dl),
            n_boot=1000,
            seed=seed,
        )
        paired_vs_a0[arm] = {
            "eval_split_delta_c_vs_A0": diff_eval,
            "light_to_dark_delta_c_vs_A0": diff_ld,
            "dark_to_light_delta_c_vs_A0": diff_dl,
        }

    return {
        "clinical_only_reference_eval_split": {k: v for k, v in clin_eval.items() if k != "risk_eval"},
        "arms": results,
        "paired_patient_comparisons_vs_A0": paired_vs_a0,
    }


def _compute_template_sensitivity(
    patient_df: pd.DataFrame,
    tiles_by_sub: dict[str, list[dict[str, Any]]],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Macenko/Vahadane validation performance across 3 distinct training-only reference templates."""
    train_df = patient_df[train_mask].copy()
    allowed_tr = set(train_df["patient_key"])

    med_tr = float(train_df["hematoxylin_mean"].median())
    light_pks = set(train_df[train_df["hematoxylin_mean"] <= med_tr]["patient_key"])
    dx_pks = set(train_df[train_df["prep_prefix"] == "DX"]["patient_key"])

    def _tiles_for(pks: set[str]) -> list[dict[str, Any]]:
        out = []
        for _, row in train_df.iterrows():
            if row["patient_key"] in pks:
                for t in tiles_by_sub.get(row["submitter_id"], []):
                    out.append({"patient_key": row["patient_key"], "tile_path": t["tile_path"]})
        return out

    eval_df = patient_df[train_mask | val_mask].reset_index(drop=True)
    tr_sub_mask = (eval_df["split_60_20_20"] == "train").to_numpy()
    va_sub_mask = (eval_df["split_60_20_20"] == "val").to_numpy()
    t_tr = eval_df.loc[tr_sub_mask, "os_time_days"].to_numpy(float)
    e_tr = eval_df.loc[tr_sub_mask, "os_event"].to_numpy(int)
    t_va = eval_df.loc[va_sub_mask, "os_time_days"].to_numpy(float)
    e_va = eval_df.loc[va_sub_mask, "os_event"].to_numpy(int)

    templates_spec = {
        "T1_all_train_median": _tiles_for(allowed_tr),
        "T2_dx_ffpe_train": _tiles_for(dx_pks),
        "T3_light_train_half": _tiles_for(light_pks),
    }
    sensitivity: dict[str, Any] = {"macenko_val_c_by_template": {}, "vahadane_val_c_by_template": {}}
    val_subset_tiles = {sub: tiles_by_sub[sub][:1] for sub in eval_df["submitter_id"]}

    for tname, t_items in templates_spec.items():
        if not t_items:
            continue
        rm = fit_training_reference_template(t_items, allowed_tr, method="macenko", template_id=tname, max_tiles=18, seed=seed)
        rv = fit_training_reference_template(t_items, allowed_tr, method="vahadane", template_id=tname, max_tiles=18, seed=seed)
        adfs, _, _ = extract_all_arm_features(
            eval_df, val_subset_tiles, ref_macenko=rm, ref_vahadane=rv, seed=seed,
            include_augmentations=False, modes=("macenko", "vahadane"),
        )
        m_eval = _fit_and_eval_cox(
            adfs["A1"].loc[tr_sub_mask, PATHOLOGY_FEATURES].to_numpy(float), t_tr, e_tr,
            adfs["A1"].loc[va_sub_mask, PATHOLOGY_FEATURES].to_numpy(float), t_va, e_va, seed=seed,
        )
        v_eval = _fit_and_eval_cox(
            adfs["A2"].loc[tr_sub_mask, PATHOLOGY_FEATURES].to_numpy(float), t_tr, e_tr,
            adfs["A2"].loc[va_sub_mask, PATHOLOGY_FEATURES].to_numpy(float), t_va, e_va, seed=seed,
        )
        sensitivity["macenko_val_c_by_template"][tname] = m_eval["c_index"]
        sensitivity["vahadane_val_c_by_template"][tname] = v_eval["c_index"]

    m_vals = list(sensitivity["macenko_val_c_by_template"].values())
    v_vals = list(sensitivity["vahadane_val_c_by_template"].values())
    sensitivity["macenko_val_c_sd"] = round(float(np.std(m_vals)), 4) if m_vals else None
    sensitivity["vahadane_val_c_sd"] = round(float(np.std(v_vals)), 4) if v_vals else None
    return sensitivity


def run_h1_1_validation(seed: int = 42) -> dict[str, Any]:
    """P3-102G: Execute A0-A5 validation & train/val cross-stain experiments WITHOUT opening test (n=27),
    then freeze selected configuration to `artifacts/h1_1_frozen_config.json`.
    """
    _spec, run_manifest = prepare_registered_run(
        "H1.1",
        seed=seed,
        tuning_datasets=["TCGA-LUAD-WSI"],
        evaluation_datasets=["TCGA-LUAD-WSI"],
        provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL, ProvenanceOrigin.DERIVED_FROM_OBSERVED],
        model_version="ws1-h1.1-validation-v1",
        parameter_version="macenko+vahadane+hed-aug-v1",
        notes="P3-102G: Strictly excludes test (n=27) partition.",
    )
    patient_df, tiles_by_sub, _ = _load_ws1_inputs()
    train_mask = (patient_df["split_60_20_20"] == "train").to_numpy()
    val_mask = (patient_df["split_60_20_20"] == "val").to_numpy()
    train_val_mask = train_mask | val_mask
    allowed_train_pks = set(patient_df.loc[train_mask, "patient_key"])

    train_items = [
        {"patient_key": row["patient_key"], "tile_path": t["tile_path"]}
        for _, row in patient_df[train_mask].iterrows()
        for t in tiles_by_sub.get(row["submitter_id"], [])
    ]
    ref_m = fit_training_reference_template(train_items, allowed_train_pks, method="macenko", template_id="H1.1_train_macenko", max_tiles=36, seed=seed)
    ref_v = fit_training_reference_template(train_items, allowed_train_pks, method="vahadane", template_id="H1.1_train_vahadane", max_tiles=36, seed=seed)

    # Extract only train + val tiles during validation! Zero access to split=='test'.
    df_tv = patient_df[train_val_mask].reset_index(drop=True)
    tr_tv_mask = (df_tv["split_60_20_20"] == "train").to_numpy()
    va_tv_mask = (df_tv["split_60_20_20"] == "val").to_numpy()
    cs_tv_mask = np.ones(len(df_tv), dtype=bool)

    arm_dfs, patient_tiles, failure_summary = extract_all_arm_features(
        df_tv, tiles_by_sub, ref_macenko=ref_m, ref_vahadane=ref_v, seed=seed
    )
    val_eval = _evaluate_arm_suite(
        arm_dfs, patient_tiles, tr_tv_mask, va_tv_mask, cross_stain_mask=cs_tv_mask, seed=seed
    )
    tmpl_sens = _compute_template_sensitivity(patient_df, tiles_by_sub, train_mask, val_mask, seed=seed)

    # Rank arms strictly on validation mean cross-stain C-index & representation KS
    ranked = sorted(
        ARMS,
        key=lambda a: (
            val_eval["arms"][a]["mean_cross_stain_c_index"],
            -(val_eval["arms"][a]["representation_and_morphology"]["mean_cross_stain_ks"] or 1.0),
        ),
        reverse=True,
    )
    best_arm = ranked[0]

    frozen_cfg = {
        "contract_id": "H1.1-FROZEN-VALIDATION-CONFIG",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "selected_arm": best_arm,
        "arm_ranking_on_trainval": [
            {
                "arm": a,
                "mean_cross_stain_c": val_eval["arms"][a]["mean_cross_stain_c_index"],
                "val_split_c": val_eval["arms"][a]["wsi_only_eval_split"]["c_index"],
                "mean_cross_stain_ks": val_eval["arms"][a]["representation_and_morphology"]["mean_cross_stain_ks"],
            }
            for a in ranked
        ],
        "reference_templates": {
            "macenko": ref_m.to_dict(),
            "vahadane": ref_v.to_dict(),
        },
        "n_aug_views": N_AUG_VIEWS,
        "cox_penalties": list(COX_PENALTIES),
        "validation_test_set_untouched": True,
        "validation_n_train": int(train_mask.sum()),
        "validation_n_val": int(val_mask.sum()),
    }
    (ARTIFACTS / "h1_1_frozen_config.json").write_text(json.dumps(frozen_cfg, indent=2) + "\n", encoding="utf-8")

    val_report = {
        "stage": "3.1B-P3-102G-VALIDATION",
        "hypothesis_id": "H1.1",
        "pixel_space_only_policy": True,
        "test_partition_opened": False,
        "normalization_failures": failure_summary,
        "template_sensitivity_trainval": tmpl_sens,
        "validation_results": val_eval,
        "frozen_configuration": frozen_cfg,
    }
    (ARTIFACTS / "h1_1_validation_report.json").write_text(json.dumps(val_report, indent=2) + "\n", encoding="utf-8")
    save_run_manifest(
        run_manifest,
        metrics={"selected_arm_on_val": best_arm, "best_trainval_cross_stain_c": val_eval["arms"][best_arm]["mean_cross_stain_c_index"]},
    )
    return val_report


def run_h1_1_locked_test(seed: int = 42, allow_retest: bool = False) -> dict[str, Any]:
    """P3-102H: Execute ONE locked evaluation on the held-out test split (n=27) & full cross-stain shift (N=141)."""
    frozen_path = ARTIFACTS / "h1_1_frozen_config.json"
    if not frozen_path.exists():
        raise RuntimeError("H1.1 frozen configuration not found. Execute P3-102G validation before opening test.")
    out_path = ARTIFACTS / "h1_1_report.json"
    if out_path.exists() and not allow_retest:
        raise RuntimeError(
            "Locked test evaluation report `artifacts/h1_1_report.json` already exists. "
            "Repeated test-set evaluation is prohibited unless allow_retest=True is explicitly audited."
        )

    frozen_cfg = json.loads(frozen_path.read_text(encoding="utf-8"))
    _spec, run_manifest = prepare_registered_run(
        "H1.1",
        seed=seed,
        tuning_datasets=["TCGA-LUAD-WSI"],
        evaluation_datasets=["TCGA-LUAD-WSI"],
        provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL, ProvenanceOrigin.DERIVED_FROM_OBSERVED],
        model_version="ws1-h1.1-locked-test-v1",
        parameter_version=f"frozen-{frozen_cfg['selected_arm']}-seed{seed}",
        notes="P3-102H: Single locked evaluation on test (n=27) and full N=141 cross-stain transfer.",
    )

    patient_df, tiles_by_sub, _ = _load_ws1_inputs()
    train_mask = (patient_df["split_60_20_20"] == "train").to_numpy()
    test_mask = (patient_df["split_60_20_20"] == "test").to_numpy()
    full_mask = np.ones(len(patient_df), dtype=bool)

    rm_d = frozen_cfg["reference_templates"]["macenko"]
    rv_d = frozen_cfg["reference_templates"]["vahadane"]
    ref_m = ReferenceTemplate(
        method="macenko", template_id=rm_d["template_id"],
        stain_matrix=np.asarray(rm_d["stain_matrix"], dtype=np.float64),
        max_concentrations=np.asarray(rm_d["max_concentrations"], dtype=np.float64),
        source_patient_keys=[], source_tile_paths=[], template_sha256=rm_d["template_sha256"],
    )
    ref_v = ReferenceTemplate(
        method="vahadane", template_id=rv_d["template_id"],
        stain_matrix=np.asarray(rv_d["stain_matrix"], dtype=np.float64),
        max_concentrations=np.asarray(rv_d["max_concentrations"], dtype=np.float64),
        source_patient_keys=[], source_tile_paths=[], template_sha256=rv_d["template_sha256"],
    )

    arm_dfs, patient_tiles, failure_summary = extract_all_arm_features(
        patient_df, tiles_by_sub, ref_macenko=ref_m, ref_vahadane=ref_v, seed=seed
    )
    test_eval = _evaluate_arm_suite(
        arm_dfs, patient_tiles, train_mask, test_mask, cross_stain_mask=full_mask, seed=seed
    )

    # Evaluate pre-registered H1.1 gate criteria on selected arm + best intervention arm (A1..A5)
    sel_arm = frozen_cfg["selected_arm"]
    best_int_arm = next(
        (x["arm"] for x in frozen_cfg.get("arm_ranking_on_trainval", []) if x["arm"] != "A0"),
        "A5",
    )
    sel_res = test_eval["arms"][sel_arm]
    sel_pair = test_eval["paired_patient_comparisons_vs_A0"].get(sel_arm, {})
    best_cs_c = sel_res["mean_cross_stain_c_index"]
    ld_diff = sel_pair.get("light_to_dark_delta_c_vs_A0", {})
    dl_diff = sel_pair.get("dark_to_light_delta_c_vs_A0", {})
    tss_var = sel_res["representation_and_morphology"]["mean_tss_variance_fraction"]

    int_res = test_eval["arms"][best_int_arm]
    int_pair = test_eval["paired_patient_comparisons_vs_A0"].get(best_int_arm, {})
    int_cs_c = int_res["mean_cross_stain_c_index"]
    int_ld = int_pair.get("light_to_dark_delta_c_vs_A0", {})
    int_dl = int_pair.get("dark_to_light_delta_c_vs_A0", {})
    int_tss = int_res["representation_and_morphology"]["mean_tss_variance_fraction"]

    def _check_gate(cs_c: float, ldd: dict, dld: dict, tss_v: float | None) -> tuple[bool, bool, bool, bool]:
        c_ok = cs_c >= 0.60
        d_ok = (
            (ldd.get("observed_difference", 0.0) >= 0.05 and ldd.get("p_value_two_sided", 1.0) < 0.05)
            or (dld.get("observed_difference", 0.0) >= 0.05 and dld.get("p_value_two_sided", 1.0) < 0.05)
        )
        t_ok = (tss_v is not None) and (tss_v <= 0.10)
        return c_ok, d_ok, t_ok, bool((c_ok or d_ok) and t_ok)

    c_thresh_met, delta_sig_met, tss_met, gate_passed = _check_gate(best_cs_c, ld_diff, dl_diff, tss_var)
    ic_ok, id_ok, it_ok, int_gate_passed = _check_gate(int_cs_c, int_ld, int_dl, int_tss)

    report = {
        "stage": "3.1B-P3-102H-LOCKED-TEST",
        "hypothesis_id": "H1.1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "governance_run_manifest": run_manifest.model_dump(mode="json"),
        "pixel_space_only_policy": True,
        "selected_arm_from_validation": sel_arm,
        "best_interventional_arm_from_validation": best_int_arm,
        "normalization_failures_full_cohort": failure_summary,
        "locked_test_and_full_cross_stain_results": test_eval,
        "h1_1_acceptance_gate_evaluation": {
            "c_index_ge_060": c_thresh_met,
            "paired_delta_c_ge_005_p_lt_005": delta_sig_met,
            "mean_tss_variance_le_010": tss_met,
            "mean_tss_variance_fraction": tss_var,
            "selected_arm_mean_cross_stain_c": best_cs_c,
            "verdict": "PASSED" if gate_passed else "FAILED",
            "interventional_arm_check": {
                "arm": best_int_arm,
                "mean_cross_stain_c": int_cs_c,
                "mean_tss_variance_fraction": int_tss,
                "c_index_ge_060": ic_ok,
                "paired_delta_c_ge_005_p_lt_005": id_ok,
                "mean_tss_variance_le_010": it_ok,
                "verdict": "PASSED" if int_gate_passed else "FAILED",
            },
        },
        "confounder_caveat": (
            "Stratified DX (FFPE) vs BS/TS (Frozen) and TSS comparisons confound tissue preparation, "
            "institutional acquisition, and staining intensity; differences cannot be attributed purely to stain color."
        ),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_run_manifest(
        run_manifest,
        metrics={
            "selected_arm": sel_arm,
            "selected_arm_mean_cross_stain_c": best_cs_c,
            "A0_mean_cross_stain_c": test_eval["arms"]["A0"]["mean_cross_stain_c_index"],
            "h1_1_gate_verdict": report["h1_1_acceptance_gate_evaluation"]["verdict"],
        },
    )
    return report
