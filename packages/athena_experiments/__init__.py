"""ATHENA Engine VIII (Phase 2.4 — External Validation, Calibration & Policy Reliability):
Independent Ablation Benchmarks, 2x2 IBS/Calibration Confounder Isolation,
Dual External Validation (OncoSG-LUAD + MSKCC-LUAD 2020), Expanded 6-Tile WSI Validation,
Stain-Batch Generalization, Identifiability & Finite-Horizon Multi-Seed RL Audit.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import skimage
import sklearn
import torch
from athena_contracts import ProvenanceOrigin, SurvivalModelResult
from athena_registry import prepare_registered_run, save_run_manifest
from athena_core import (
    CoxRidge,
    WeightedSplitConformal,
    _km_censoring_curve,
    bootstrap_ci,
    concordance_index,
    integrated_brier_score,
    paired_bootstrap_difference,
    paired_bootstrap_ibs_difference,
    proportional_hazards_diagnostic,
    survival_calibration_at_landmarks,
    time_dependent_auc_with_ci,
    uno_c_index,
)
from athena_data import (
    ROOT,
    build_harmonized_real_cohorts,
    load_mskcc_external_cohort,
    load_oncosg_external_cohort,
    load_raw_manifest_sha256,
    missingness_report,
    patient_folds,
    treatment_episodes,
    verify_crosswalk_and_exclusions,
    verify_full_manifest_integrity,
)
from athena_multimodal import (
    FoldImputerScaler,
    GenomicGuidedCrossAttentionFusion,
    cox_partial_likelihood_loss,
    extract_raw_clinical_matrix,
    extract_raw_wsi_matrix,
)
from athena_omics import extract_omics_feature_matrix
from athena_rl import (
    evaluate_policies,
    multi_seed_cql_benchmark,
    prior_distribution_sensitivity,
    rollout,
)
from athena_simulation import (
    heuristic_patient_params,
    local_identifiability,
    run_counterfactual_laboratory,
)
from athena_vision import (
    PATHOLOGY_FEATURES,
    assess_tile_sampling_and_stain_variation,
    benchmark_monuseg,
    build_wsi_feature_table,
    build_wsi_unet_feature_table,
)

ARTIFACTS_DIR = ROOT / "artifacts"
PENALTY_GRID = (0.5, 2.0, 8.0, 25.0)
CV_SEEDS = (42, 43, 44, 45, 46)
LANDMARKS = np.array([365.25, 730.5, 1095.75], dtype=np.float64)


def _ibs_eval_grid(t: np.ndarray, e: np.ndarray, n_grid: int = 8) -> np.ndarray:
    km_t, km_g = _km_censoring_curve(t, e)
    valid = km_t[km_g >= 0.15]
    tau_hi = float(valid.max()) if len(valid) > 1 else float(np.percentile(t, 85))
    ev_t = t[e.astype(bool)]
    tau_lo = float(np.percentile(ev_t, 10)) if len(ev_t) > 5 else float(np.percentile(t, 10))
    tau_hi = max(tau_hi, tau_lo + 30.0)
    return np.linspace(max(1.0, tau_lo), tau_hi, n_grid)


def _select_cox_penalty(X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, seed: int, criterion: str = "c_index") -> float:
    """Inner 3-fold stratified CV inside training fold to pick L2 penalty by Harrell's C or Cox partial NLL."""
    rng = np.random.default_rng(seed)
    inner_f = np.empty(len(t_tr), dtype=np.int64)
    for ev in (0, 1):
        idx = np.where(e_tr == ev)[0]
        rng.shuffle(idx)
        inner_f[idx] = np.arange(len(idx)) % 3

    best_pen, best_score = PENALTY_GRID[1], -1e18
    for pen in PENALTY_GRID:
        oof = np.zeros(len(t_tr), dtype=np.float64)
        nlls = []
        for k in range(3):
            m_tr = inner_f != k
            m_va = inner_f == k
            imp = FoldImputerScaler().fit(X_tr[m_tr])
            X_va_s = imp.transform(X_tr[m_va])
            mdl = CoxRidge(penalty=pen).fit(imp.transform(X_tr[m_tr]), t_tr[m_tr], e_tr[m_tr])
            oof[m_va] = mdl.predict_risk(X_va_s)
            nlls.append(mdl.partial_nll(X_va_s, t_tr[m_va], e_tr[m_va]))
        if criterion == "nll":
            score = -float(np.nanmean(nlls)) if nlls else -1e18
        else:
            score = concordance_index(t_tr, oof, e_tr)
        if np.isfinite(score) and score > best_score:
            best_score, best_pen = score, pen
    return best_pen


def _assemble_survival_result(
    tier_id: str,
    tier_name: str,
    population: str,
    t: np.ndarray,
    e: np.ndarray,
    oof_risk: np.ndarray,
    fold_cs: list[float],
    oof_surv: np.ndarray | None,
    eval_t: np.ndarray | None,
    seed: int,
    notes: str,
    n_boot: int = 500,
) -> SurvivalModelResult:
    pooled_c = concordance_index(t, oof_risk, e)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t[idx], oof_risk[idx], e[idx]), len(t), n_boot=n_boot, seed=seed)
    uno_c = uno_c_index(t, oof_risk, e)
    uno_lo, uno_hi = bootstrap_ci(lambda idx: uno_c_index(t[idx], oof_risk[idx], e[idx]), len(t), n_boot=min(300, n_boot), seed=seed)
    td_auc = time_dependent_auc_with_ci(t, oof_risk, e, n_boot=min(250, n_boot), seed=seed)
    ibs_val, ibs_null = None, None
    if oof_surv is not None and eval_t is not None:
        ibs_res = integrated_brier_score(t, e, oof_surv, eval_t)
        ibs_val = ibs_res["integrated_brier_score"]
        ibs_null = ibs_res["integrated_brier_km_null"]
    return SurvivalModelResult(
        tier_id=tier_id,
        tier_name=tier_name,
        population=population,
        n_patients=len(t),
        n_events=int(e.sum()),
        c_index_mean=round(float(np.mean(fold_cs)), 4),
        c_index_sd=round(float(np.std(fold_cs)), 4),
        c_index_pooled_oof=round(pooled_c, 4),
        c_index_pooled_ci95=(round(ci_lo, 4), round(ci_hi, 4)),
        uno_c_index=round(uno_c, 4) if np.isfinite(uno_c) else None,
        uno_c_index_ci95=(round(uno_lo, 4), round(uno_hi, 4)) if np.isfinite(uno_lo) else None,
        integrated_brier_score=ibs_val,
        integrated_brier_km_null=ibs_null,
        iauc=td_auc["iauc"],
        iauc_ci95=td_auc["iauc_ci95"],
        time_dependent_auc=td_auc["aucs"],
        time_dependent_auc_ci95=td_auc["auc_ci95"],
        notes=notes,
    )


def _cv_cox_benchmark(
    X_raw: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    folds: np.ndarray,
    tier_id: str,
    tier_name: str,
    population: str,
    seed: int = 42,
    notes: str = "",
    eval_t_override: np.ndarray | None = None,
    penalty_criterion: str = "c_index",
    recalibrate_slope: bool = False,
) -> dict[str, Any]:
    """Run 5-fold patient-level CV with strictly fold-internal imputation, scaling, and optional Cox recalibration."""
    n_folds = int(folds.max()) + 1
    eval_t = eval_t_override if eval_t_override is not None else _ibs_eval_grid(t, e)
    oof_risk = np.zeros(len(t), dtype=np.float64)
    oof_surv = np.zeros((len(t), len(eval_t)), dtype=np.float64)
    oof_surv_lm = np.zeros((len(t), len(LANDMARKS)), dtype=np.float64)
    fold_cs = []

    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        pen = _select_cox_penalty(X_raw[tr], t[tr], e[tr], seed=seed + f, criterion=penalty_criterion)
        imp = FoldImputerScaler().fit(X_raw[tr])
        X_tr_s = imp.transform(X_raw[tr])
        X_te_s = imp.transform(X_raw[te])
        mdl = CoxRidge(penalty=pen).fit(X_tr_s, t[tr], e[tr])
        r_tr = mdl.predict_risk(X_tr_s)
        r_te = mdl.predict_risk(X_te_s)
        sd = max(1e-6, float(np.std(r_tr)))
        oof_risk[te] = (r_te - np.mean(r_tr)) / sd
        if recalibrate_slope:
            # Fit 1-parameter Cox slope recalibrator using inner-CV OOF risk strictly inside training fold
            rng = np.random.default_rng(seed + f)
            inner_f = np.empty(int(tr.sum()), dtype=np.int64)
            for ev in (0, 1):
                idx = np.where(e[tr] == ev)[0]
                rng.shuffle(idx)
                inner_f[idx] = np.arange(len(idx)) % 3
            in_oof = np.zeros(int(tr.sum()), dtype=np.float64)
            for k in range(3):
                m_tr, m_va = inner_f != k, inner_f == k
                imp_i = FoldImputerScaler().fit(X_raw[tr][m_tr])
                m_i = CoxRidge(penalty=pen).fit(imp_i.transform(X_raw[tr][m_tr]), t[tr][m_tr], e[tr][m_tr])
                in_oof[m_va] = m_i.predict_risk(imp_i.transform(X_raw[tr][m_va]))
            mu_i, sd_i = float(np.mean(in_oof)), max(1e-6, float(np.std(in_oof)))
            cal_mdl = CoxRidge(penalty=0.01).fit(((in_oof - mu_i) / sd_i)[:, None], t[tr], e[tr])
            z_te = ((r_te - mu_i) / sd_i)[:, None]
            oof_surv[te] = cal_mdl.predict_survival(z_te, eval_t)
            oof_surv_lm[te] = cal_mdl.predict_survival(z_te, LANDMARKS)
        else:
            oof_surv[te] = mdl.predict_survival(X_te_s, eval_t)
            oof_surv_lm[te] = mdl.predict_survival(X_te_s, LANDMARKS)
        c_f = concordance_index(t[te], r_te, e[te])
        if np.isfinite(c_f):
            fold_cs.append(c_f)

    res = _assemble_survival_result(
        tier_id, tier_name, population, t, e, oof_risk, fold_cs, oof_surv, eval_t, seed, notes,
    )
    return {
        "result": res,
        "oof_risk": oof_risk,
        "oof_surv": oof_surv,
        "eval_t": eval_t,
        "oof_surv_lm": oof_surv_lm,
    }


def _cv_late_fusion_cox(
    X_branches: list[np.ndarray],
    t: np.ndarray,
    e: np.ndarray,
    folds: np.ndarray,
    tier_id: str,
    tier_name: str,
    population: str,
    seed: int = 42,
    notes: str = "",
    eval_t_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strict nested late fusion across modality branches."""
    n_folds = int(folds.max()) + 1
    eval_t = eval_t_override if eval_t_override is not None else _ibs_eval_grid(t, e)
    oof_meta = np.zeros(len(t), dtype=np.float64)
    oof_surv = np.zeros((len(t), len(eval_t)), dtype=np.float64)
    oof_surv_lm = np.zeros((len(t), len(LANDMARKS)), dtype=np.float64)
    fold_cs = []

    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        rng = np.random.default_rng(seed + f)
        inner_f = np.empty(int(tr.sum()), dtype=np.int64)
        for ev in (0, 1):
            idx = np.where(e[tr] == ev)[0]
            rng.shuffle(idx)
            inner_f[idx] = np.arange(len(idx)) % 3

        tr_meta_cols, te_meta_cols = [], []
        for X_b in X_branches:
            X_b_tr, X_b_te = X_b[tr], X_b[te]
            inner_oof = np.zeros(len(X_b_tr), dtype=np.float64)
            pen = _select_cox_penalty(X_b_tr, t[tr], e[tr], seed=seed + f)
            for k in range(3):
                m_tr = inner_f != k
                m_va = inner_f == k
                imp_in = FoldImputerScaler().fit(X_b_tr[m_tr])
                mdl_in = CoxRidge(penalty=pen).fit(imp_in.transform(X_b_tr[m_tr]), t[tr][m_tr], e[tr][m_tr])
                inner_oof[m_va] = mdl_in.predict_risk(imp_in.transform(X_b_tr[m_va]))
            imp_full = FoldImputerScaler().fit(X_b_tr)
            mdl_full = CoxRidge(penalty=pen).fit(imp_full.transform(X_b_tr), t[tr], e[tr])
            te_pred = mdl_full.predict_risk(imp_full.transform(X_b_te))
            mu, sd = float(np.mean(inner_oof)), max(1e-6, float(np.std(inner_oof)))
            tr_meta_cols.append((inner_oof - mu) / sd)
            te_meta_cols.append((te_pred - mu) / sd)

        Z_tr = np.column_stack(tr_meta_cols)
        Z_te = np.column_stack(te_meta_cols)
        meta_mdl = CoxRidge(penalty=1.0).fit(Z_tr, t[tr], e[tr])
        r_tr = meta_mdl.predict_risk(Z_tr)
        r_te = meta_mdl.predict_risk(Z_te)
        oof_meta[te] = (r_te - np.mean(r_tr)) / max(1e-6, float(np.std(r_tr)))
        oof_surv[te] = meta_mdl.predict_survival(Z_te, eval_t)
        oof_surv_lm[te] = meta_mdl.predict_survival(Z_te, LANDMARKS)
        c_f = concordance_index(t[te], r_te, e[te])
        if np.isfinite(c_f):
            fold_cs.append(c_f)

    res = _assemble_survival_result(
        tier_id, tier_name, population, t, e, oof_meta, fold_cs, oof_surv, eval_t, seed, notes,
    )
    return {
        "result": res,
        "oof_risk": oof_meta,
        "oof_surv": oof_surv,
        "eval_t": eval_t,
        "oof_surv_lm": oof_surv_lm,
    }


def _cv_l4_cross_attention(
    X_clin: np.ndarray,
    X_vis: np.ndarray,
    X_gene: np.ndarray,
    X_path: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    folds: np.ndarray,
    seed: int = 42,
) -> tuple[SurvivalModelResult, dict[str, float], np.ndarray]:
    """Train GenomicGuidedCrossAttentionFusion strictly inside each fold with Cox partial-likelihood + InfoNCE."""
    n_folds = int(folds.max()) + 1
    oof_full, oof_no_vis, oof_no_gen = np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t))
    fold_cs = []

    for f in range(n_folds):
        torch.manual_seed(seed + f)
        tr = folds != f
        te = folds == f

        imp_c = FoldImputerScaler().fit(X_clin[tr])
        imp_v = FoldImputerScaler().fit(X_vis[tr])
        Xc_tr, Xc_te = torch.tensor(imp_c.transform(X_clin[tr])), torch.tensor(imp_c.transform(X_clin[te]))
        Xv_tr, Xv_te = torch.tensor(imp_v.transform(X_vis[tr])), torch.tensor(imp_v.transform(X_vis[te]))
        Xg_tr, Xg_te = torch.tensor(X_gene[tr], dtype=torch.float32), torch.tensor(X_gene[te], dtype=torch.float32)
        Xp_tr, Xp_te = torch.tensor(X_path[tr], dtype=torch.float32), torch.tensor(X_path[te], dtype=torch.float32)
        t_tr_t, e_tr_t = torch.tensor(t[tr], dtype=torch.float32), torch.tensor(e[tr], dtype=torch.float32)

        model = GenomicGuidedCrossAttentionFusion(
            clin_dim=X_clin.shape[1],
            vis_dim=X_vis.shape[1],
            gene_dim=X_gene.shape[1],
            n_pathways=X_path.shape[1],
            token_dim=12,
            p_drop=0.20,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
        model.train()
        for _ep in range(70):
            out = model(Xc_tr, Xv_tr, Xg_tr, Xp_tr)
            loss = cox_partial_likelihood_loss(out["risk_score"], t_tr_t, e_tr_t) + 0.05 * out["infonce_loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            r_tr = model(Xc_tr, Xv_tr, Xg_tr, Xp_tr)["risk_score"].numpy()
            r_te = model(Xc_te, Xv_te, Xg_te, Xp_te)["risk_score"].numpy()
            r_novis = model(Xc_te, Xv_te, Xg_te, Xp_te, modality_mask=(1.0, 0.0, 1.0))["risk_score"].numpy()
            r_nogen = model(Xc_te, Xv_te, Xg_te, Xp_te, modality_mask=(1.0, 1.0, 0.0))["risk_score"].numpy()

        mu, sd = float(np.mean(r_tr)), max(1e-6, float(np.std(r_tr)))
        oof_full[te] = (r_te - mu) / sd
        oof_no_vis[te] = (r_novis - mu) / sd
        oof_no_gen[te] = (r_nogen - mu) / sd
        c_f = concordance_index(t[te], r_te, e[te])
        if np.isfinite(c_f):
            fold_cs.append(c_f)

    res = _assemble_survival_result(
        "L4_wsi",
        "Structural Fusion (Genomic-Guided Cross-Attention + InfoNCE)",
        "TCGA-LUAD Matched WSI+Omics+Clinical",
        t, e, oof_full, fold_cs, None, None, seed,
        "Trained with Cox partial likelihood inside each CV fold.",
    )
    dropout_audit = {
        "full_modalities_pooled_c": res.c_index_pooled_oof,
        "missing_wsi_pooled_c": round(concordance_index(t, oof_no_vis, e), 4),
        "missing_omics_pooled_c": round(concordance_index(t, oof_no_gen, e), 4),
    }
    return res, dropout_audit, oof_full


def _external_transfer_eval(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te: np.ndarray,
    t_te: np.ndarray,
    e_te: np.ndarray,
    seed: int = 42,
    include_calibration: bool = False,
    penalty_criterion: str = "c_index",
    eval_t_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly train-cohort-only pipeline (penalty, imputer, scaler, Cox beta, Breslow H0) -> external cohort."""
    pen = _select_cox_penalty(X_tr, t_tr, e_tr, seed=seed, criterion=penalty_criterion)
    imp = FoldImputerScaler().fit(X_tr)
    X_tr_s = imp.transform(X_tr)
    X_te_s = imp.transform(X_te)
    mdl = CoxRidge(penalty=pen).fit(X_tr_s, t_tr, e_tr)
    pred_te = mdl.predict_risk(X_te_s)
    c_val = concordance_index(t_te, pred_te, e_te)
    uno_c = uno_c_index(t_te, pred_te, e_te)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t_te[idx], pred_te[idx], e_te[idx]), len(t_te), n_boot=500, seed=seed)
    uno_lo, uno_hi = bootstrap_ci(lambda idx: uno_c_index(t_te[idx], pred_te[idx], e_te[idx]), len(t_te), n_boot=300, seed=seed)
    eval_t = eval_t_override if eval_t_override is not None else _ibs_eval_grid(t_te, e_te)
    surv_te = mdl.predict_survival(X_te_s, eval_t)
    ibs_res = integrated_brier_score(t_te, e_te, surv_te, eval_t)
    td_auc = time_dependent_auc_with_ci(t_te, pred_te, e_te, n_boot=250, seed=seed)
    out = {
        "n_train": int(len(t_tr)),
        "n_test": int(len(t_te)),
        "events_test": int(e_te.sum()),
        "penalty_criterion": penalty_criterion,
        "selected_penalty": pen,
        "c_index": round(c_val, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "uno_c_index": round(uno_c, 4) if np.isfinite(uno_c) else None,
        "uno_ci95": [round(uno_lo, 4), round(uno_hi, 4)] if np.isfinite(uno_lo) else None,
        "integrated_brier_score": ibs_res["integrated_brier_score"],
        "integrated_brier_km_null": ibs_res["integrated_brier_km_null"],
        "iauc": td_auc["iauc"],
        "iauc_ci95": list(td_auc["iauc_ci95"]) if td_auc["iauc_ci95"] else None,
        "time_dependent_auc": td_auc["aucs"],
        "_raw_risk": pred_te,
        "_raw_surv": surv_te,
        "_eval_t": eval_t,
    }
    if include_calibration:
        surv_lm = mdl.predict_survival(X_te_s, LANDMARKS)
        out["landmark_calibration_1y_2y_3y"] = survival_calibration_at_landmarks(t_te, e_te, surv_lm, LANDMARKS)
    return out


def _external_late_fusion_eval(
    X_tr_branches: list[np.ndarray],
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te_branches: list[np.ndarray],
    t_te: np.ndarray,
    e_te: np.ndarray,
    seed: int = 42,
    eval_t_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit nested late-fusion meta-Cox strictly inside training cohort, then evaluate zero-shot externally."""
    rng = np.random.default_rng(seed)
    tr_folds = np.empty(len(t_tr), dtype=np.int64)
    for ev in (0, 1):
        idx = np.where(e_tr == ev)[0]
        rng.shuffle(idx)
        tr_folds[idx] = np.arange(len(idx)) % 5

    tr_meta_cols, te_meta_cols = [], []
    for X_b_tr, X_b_te in zip(X_tr_branches, X_te_branches):
        inner_oof = np.zeros(len(X_b_tr), dtype=np.float64)
        pen = _select_cox_penalty(X_b_tr, t_tr, e_tr, seed=seed)
        for k in range(5):
            m_tr, m_va = tr_folds != k, tr_folds == k
            imp_k = FoldImputerScaler().fit(X_b_tr[m_tr])
            mdl_k = CoxRidge(penalty=pen).fit(imp_k.transform(X_b_tr[m_tr]), t_tr[m_tr], e_tr[m_tr])
            inner_oof[m_va] = mdl_k.predict_risk(imp_k.transform(X_b_tr[m_va]))
        imp_full = FoldImputerScaler().fit(X_b_tr)
        mdl_full = CoxRidge(penalty=pen).fit(imp_full.transform(X_b_tr), t_tr, e_tr)
        te_pred = mdl_full.predict_risk(imp_full.transform(X_b_te))
        mu, sd = float(np.mean(inner_oof)), max(1e-6, float(np.std(inner_oof)))
        tr_meta_cols.append((inner_oof - mu) / sd)
        te_meta_cols.append((te_pred - mu) / sd)

    Z_tr, Z_te = np.column_stack(tr_meta_cols), np.column_stack(te_meta_cols)
    meta_mdl = CoxRidge(penalty=1.0).fit(Z_tr, t_tr, e_tr)
    pred_te = meta_mdl.predict_risk(Z_te)
    c_val = concordance_index(t_te, pred_te, e_te)
    uno_c = uno_c_index(t_te, pred_te, e_te)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t_te[idx], pred_te[idx], e_te[idx]), len(t_te), n_boot=500, seed=seed)
    uno_lo, uno_hi = bootstrap_ci(lambda idx: uno_c_index(t_te[idx], pred_te[idx], e_te[idx]), len(t_te), n_boot=300, seed=seed)
    eval_t = eval_t_override if eval_t_override is not None else _ibs_eval_grid(t_te, e_te)
    surv_te = meta_mdl.predict_survival(Z_te, eval_t)
    ibs_res = integrated_brier_score(t_te, e_te, surv_te, eval_t)
    td_auc = time_dependent_auc_with_ci(t_te, pred_te, e_te, n_boot=250, seed=seed)
    surv_lm = meta_mdl.predict_survival(Z_te, LANDMARKS)
    return {
        "n_train": int(len(t_tr)),
        "n_test": int(len(t_te)),
        "events_test": int(e_te.sum()),
        "c_index": round(c_val, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "uno_c_index": round(uno_c, 4) if np.isfinite(uno_c) else None,
        "uno_ci95": [round(uno_lo, 4), round(uno_hi, 4)] if np.isfinite(uno_lo) else None,
        "integrated_brier_score": ibs_res["integrated_brier_score"],
        "integrated_brier_km_null": ibs_res["integrated_brier_km_null"],
        "iauc": td_auc["iauc"],
        "iauc_ci95": list(td_auc["iauc_ci95"]) if td_auc["iauc_ci95"] else None,
        "time_dependent_auc": td_auc["aucs"],
        "landmark_calibration_1y_2y_3y": survival_calibration_at_landmarks(t_te, e_te, surv_lm, LANDMARKS),
        "_raw_risk": pred_te,
        "_raw_surv": surv_te,
        "_eval_t": eval_t,
    }


def _clean_ext_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _evaluate_external_cohort(
    name: str,
    desc: str,
    df_ext: pd.DataFrame,
    X_stage_tr: np.ndarray,
    X_clin_tr: np.ndarray,
    X_omics_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    df_p = df_ext[df_ext["omics_profiled"] == 1].reset_index(drop=True)
    Xc_e, _ = extract_raw_clinical_matrix(df_p)
    Xs_e = Xc_e[:, [2, 5]]
    Xg_e, Xp_e, _ = extract_omics_feature_matrix(df_p)
    Xo_e = np.hstack([Xg_e, Xp_e])
    t_e, e_e = df_p["os_time_days"].to_numpy(float), df_p["os_event"].to_numpy(int)
    eval_t = _ibs_eval_grid(t_e, e_e)

    X_co_tr = np.hstack([X_clin_tr, X_omics_tr])
    X_co_e = np.hstack([Xc_e, Xo_e])

    m_stage = _external_transfer_eval(X_stage_tr, t_tr, e_tr, Xs_e, t_e, e_e, seed=seed, include_calibration=True, eval_t_override=eval_t)
    m_clin_c = _external_transfer_eval(X_clin_tr, t_tr, e_tr, Xc_e, t_e, e_e, seed=seed, include_calibration=True, penalty_criterion="c_index", eval_t_override=eval_t)
    m_clin_nll = _external_transfer_eval(X_clin_tr, t_tr, e_tr, Xc_e, t_e, e_e, seed=seed, include_calibration=True, penalty_criterion="nll", eval_t_override=eval_t)
    m_omics = _external_transfer_eval(X_omics_tr, t_tr, e_tr, Xo_e, t_e, e_e, seed=seed, include_calibration=False, eval_t_override=eval_t)
    m_comb_cat = _external_transfer_eval(X_co_tr, t_tr, e_tr, X_co_e, t_e, e_e, seed=seed, include_calibration=True, eval_t_override=eval_t)
    m_comb_lf = _external_late_fusion_eval([X_clin_tr, X_omics_tr], t_tr, e_tr, [Xc_e, Xo_e], t_e, e_e, seed=seed, eval_t_override=eval_t)

    paired_c = {
        "clinical_cpen_minus_stage": _paired_c_diff(t_e, e_e, m_clin_c["_raw_risk"], m_stage["_raw_risk"], seed=seed),
        "combined_late_fusion_minus_clinical_cpen": _paired_c_diff(t_e, e_e, m_comb_lf["_raw_risk"], m_clin_c["_raw_risk"], seed=seed),
        "combined_concat_minus_clinical_cpen": _paired_c_diff(t_e, e_e, m_comb_cat["_raw_risk"], m_clin_c["_raw_risk"], seed=seed),
        "combined_late_fusion_minus_stage": _paired_c_diff(t_e, e_e, m_comb_lf["_raw_risk"], m_stage["_raw_risk"], seed=seed),
    }
    paired_ibs = {
        "clinical_nll_minus_clinical_cpen_ibs": paired_bootstrap_ibs_difference(t_e, e_e, m_clin_nll["_raw_surv"], m_clin_c["_raw_surv"], eval_t, n_boot=600, seed=seed),
        "combined_late_fusion_minus_clinical_cpen_ibs": paired_bootstrap_ibs_difference(t_e, e_e, m_comb_lf["_raw_surv"], m_clin_c["_raw_surv"], eval_t, n_boot=600, seed=seed),
        "combined_late_fusion_minus_clinical_nll_ibs": paired_bootstrap_ibs_difference(t_e, e_e, m_comb_lf["_raw_surv"], m_clin_nll["_raw_surv"], eval_t, n_boot=600, seed=seed),
        "combined_concat_minus_clinical_cpen_ibs": paired_bootstrap_ibs_difference(t_e, e_e, m_comb_cat["_raw_surv"], m_clin_c["_raw_surv"], eval_t, n_boot=600, seed=seed),
    }

    return {
        "cohort_name": name,
        "cohort_description": desc,
        "train_cohort": "TCGA-LUAD + CPTAC-LUAD (N=507)",
        "stage_only": _clean_ext_dict(m_stage),
        "clinical": _clean_ext_dict(m_clin_c),
        "clinical_nll_penalty": _clean_ext_dict(m_clin_nll),
        "omics": _clean_ext_dict(m_omics),
        "combined_concat": _clean_ext_dict(m_comb_cat),
        "combined_late_fusion": _clean_ext_dict(m_comb_lf),
        "paired_c_index_differences": paired_c,
        "paired_ibs_differences": paired_ibs,
    }


def _paired_c_diff(t: np.ndarray, e: np.ndarray, risk_a: np.ndarray, risk_b: np.ndarray, seed: int) -> dict[str, Any]:
    return paired_bootstrap_difference(
        lambda idx: concordance_index(t[idx], risk_a[idx], e[idx]),
        lambda idx: concordance_index(t[idx], risk_b[idx], e[idx]),
        len(t),
        n_boot=2000,
        seed=seed,
    )


def _write_cards(report: dict[str, Any]) -> None:
    """Write machine-readable Model Card and Experiment Card (Phase 2.4)."""
    fz = report["reproducibility_freeze"]
    full = {m["tier_id"]: m for m in report["survival_benchmarks_full_luad"]}
    mono = report["histopathology_validation"]["monuseg_2018_benchmark"]
    rl_ms = report["simulator_rl_benchmark"]["multi_seed_stability_and_uncertainty"]
    ext = report["external_cross_cohort_generalization"]

    model_card = {
        "schema_version": "1.1.0",
        "platform": "ATHENA Phase 2.4",
        "intended_use": "Research prototype evaluating multimodal oncology representations, calibration/IBS confounders, external transfer, and simulator-trained offline RL under partial observability.",
        "prohibited_uses": [
            "Clinical treatment recommendation or individual patient prognosis.",
            "Inferring in-vivo clonal parameters without longitudinal tumour burden measurements.",
        ],
        "models": [
            {
                "name": "L0_stage_only / L0_all / L0_all_nll / L0_all_recalibrated / L3_all Survival CoxRidge",
                "origin": "OBSERVED_EXTERNAL",
                "training_population": "TCGA-LUAD (n=301, 105 events) + CPTAC-LUAD (n=206 profiled, 57 events); pooled N=507, 162 events.",
                "external_test_populations": [
                    "TCGA <-> CPTAC cross-cohort",
                    "OncoSG LUAD 2020 (Chen et al., Nat Genet 2020)",
                    "MSKCC LUAD 2020 (J Thorac Oncol 2020)",
                ],
                "observed_performance": {
                    "L0_stage_only_oof_c": full["L0_stage_only"]["c_index_pooled_oof"],
                    "L0_all_oof_c": full["L0_all"]["c_index_pooled_oof"],
                    "L3_all_oof_c": full["L3_all"]["c_index_pooled_oof"],
                    "L3_minus_L0_delta_c": report["statistical_verification"]["paired_bootstrap_c_index_differences"]["full_luad_L3_minus_L0"],
                    "oncosg_clinical_c": ext.get("independent_oncosg_luad_2020", {}).get("clinical", {}).get("c_index"),
                    "mskcc_clinical_c": ext.get("independent_mskcc_luad_2020", {}).get("clinical", {}).get("c_index"),
                },
                "known_limitations": [
                    "20-gene + pathway omics do not significantly improve Harrell's C-index over clinical covariates or stage alone.",
                    "Scale-invariant C-index penalty selection shrinks beta (causing slope >> 1 and inflated IBS); recalibrating clinical risk accounts for apparent late-fusion IBS gains.",
                ],
            },
            {
                "name": "WSI Nuclei + Delaunay Spatial Graph Pipeline (Otsu+Watershed & TinyNucleiUNet)",
                "origin": "DERIVED_FROM_OBSERVED",
                "training_population": "Otsu+watershed: unsupervised. TinyNucleiUNet: MoNuSeg 2018 train split (37 slides).",
                "evaluation_populations": [
                    "MoNuSeg 2018 test split (14 slides, 6697 GT nuclei)",
                    f"TCGA-LUAD matched WSI subset (n={report['cohort_summary']['real_wsi_matched_patients']}, up to 6 tiles/slide)",
                ],
                "observed_performance": {
                    "monuseg_otsu_summary": mono.get("raw_otsu_watershed_summary"),
                    "monuseg_unet_summary": mono.get("learned_tiny_unet_summary"),
                },
                "known_limitations": [
                    "Heuristic cell classes remain size/shape proxies without immunohistochemical validation.",
                    "Cross-stain and 3-vs-6 tile checks expose sensitivity to tissue sampling and staining shifts.",
                ],
            },
            {
                "name": "Offline CQL(H) Adaptive Therapy Policy (observable vs oracle)",
                "origin": "SIMULATOR_TRAINED",
                "training_population": "Mechanistic Lotka-Volterra + 2-compartment PK/PD simulator (120 simulated patients/seed, PRIOR_HEURISTIC ranges).",
                "evaluation_population": "80 matched held-out simulated patients across 5 seeds with finite-horizon terminal done=1.0 and time_remaining state.",
                "observed_performance": rl_ms["summary"],
                "known_limitations": [
                    "Zero real clinical treatment-response transitions; strictly simulator-trained.",
                    "High exact-action disagreement across seeds stems from small Q-margins across adjacent doses; FQE error concentrates on low-support long-survival trajectories.",
                ],
            },
        ],
    }

    experiment_card = {
        "experiment_id": report["experiment_id"],
        "phase_tag": report["phase_tag"],
        "timestamp_utc": report["timestamp_utc"],
        "manifest_sha256": report["manifest_sha256"],
        "all_manifest_hashes_verified": fz["manifest_integrity"]["all_verified"],
        "crosswalk_reconciles": fz["crosswalk_reconciliation"]["reconciles_raw_equals_included_plus_excluded"],
        "primary_seed": fz["primary_seed"],
        "cv_seeds": fz["cv_seeds"],
        "runtime_versions": fz["runtime_versions"],
        "reproduction_commands": [
            "python scripts/fetch_monuseg_test.py",
            "python scripts/fetch_phase23_external.py",
            "python scripts/fetch_phase24_external.py",
            "python scripts/run_experiment.py",
            "python -m pytest -p no:langsmith -p no:logfire -v",
        ],
    }
    (ARTIFACTS_DIR / "model_card.json").write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "experiment_card.json").write_text(json.dumps(experiment_card, indent=2), encoding="utf-8")


def run_full_phase2_benchmark(
    seed: int = 42,
    rebuild_wsi_features: bool = True,
    hypothesis_id: str | None = None,
    tuning_datasets: list[str] | None = None,
    evaluation_datasets: list[str] | None = None,
) -> dict[str, Any]:
    """Run the audited reference benchmark suite under mandatory Phase 3.0 hypothesis registration."""
    _spec, run_manifest = prepare_registered_run(
        hypothesis_id,
        seed=seed,
        tuning_datasets=tuning_datasets if tuning_datasets is not None else ["TCGA-LUAD", "CPTAC-LUAD"],
        evaluation_datasets=evaluation_datasets if evaluation_datasets is not None else ["TCGA-LUAD", "CPTAC-LUAD", "ONCOSG-LUAD", "MSKCC-LUAD"],
        provenance_origins=[
            ProvenanceOrigin.OBSERVED_EXTERNAL,
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            ProvenanceOrigin.PRIOR_HEURISTIC,
            ProvenanceOrigin.SIMULATED_MECHANISTIC,
            ProvenanceOrigin.SIMULATOR_TRAINED,
        ],
        model_version="v2.4-reference-suite",
        parameter_version="cox-ridge+finite-horizon-cql-v2.4",
    )
    if rebuild_wsi_features:
        build_wsi_feature_table(write_graphs=True)

    manifest_audit = verify_full_manifest_integrity()
    df = build_harmonized_real_cohorts(write=True)
    crosswalk_reconciliation = verify_crosswalk_and_exclusions()
    miss_df = missingness_report(df)
    ep_df = treatment_episodes(df)

    # 1. Full Profiled LUAD Survival Benchmarks + 2x2 Calibration/IBS Confounder Ablation
    prof_mask = df["omics_profiled"].to_numpy(dtype=bool)
    df_prof = df[prof_mask].reset_index(drop=True)
    X_clin_all, clin_names = extract_raw_clinical_matrix(df_prof)
    X_stage_all = X_clin_all[:, [2, 5]]
    X_gene_all, X_path_all, _ = extract_omics_feature_matrix(df_prof)
    X_omics_all = np.hstack([X_gene_all, X_path_all])
    t_all = df_prof["os_time_days"].to_numpy(dtype=np.float64)
    e_all = df_prof["os_event"].to_numpy(dtype=np.int64)
    folds_all = patient_folds(df_prof, k=5, seed=seed)
    shared_eval_t = _ibs_eval_grid(t_all, e_all)

    out_stage = _cv_cox_benchmark(
        X_stage_all, t_all, e_all, folds_all,
        "L0_stage_only", "L0s — Stage Only (CoxRidge)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="AJCC pathologic stage + miss_stage only.", eval_t_override=shared_eval_t,
    )
    out_l0 = _cv_cox_benchmark(
        X_clin_all, t_all, e_all, folds_all,
        "L0_all", "L0 — Clinical Tabular (C-index penalty)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Inner-CV penalty chosen by scale-invariant C-index.", eval_t_override=shared_eval_t,
    )
    out_l0_nll = _cv_cox_benchmark(
        X_clin_all, t_all, e_all, folds_all,
        "L0_all_nll", "L0n — Clinical Tabular (Partial-NLL penalty)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Inner-CV penalty chosen by Cox partial log-likelihood.", eval_t_override=shared_eval_t,
        penalty_criterion="nll",
    )
    out_l0_recal = _cv_cox_benchmark(
        X_clin_all, t_all, e_all, folds_all,
        "L0_all_recalibrated", "L0r — Clinical Tabular (Slope-Recalibrated)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Fold-internal 1-param Cox slope recalibration on inner OOF risk.", eval_t_override=shared_eval_t,
        recalibrate_slope=True,
    )
    out_l3_clin_meta = _cv_late_fusion_cox(
        [X_clin_all], t_all, e_all, folds_all,
        "L3_clin_only_meta", "L3c — Clinical-Only Meta-Cox (No Omics)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Isolates meta-Cox penalty=1.0 rescaling without omics branch.", eval_t_override=shared_eval_t,
    )
    out_l2 = _cv_cox_benchmark(
        X_omics_all, t_all, e_all, folds_all,
        "L2_all", "L2 — Omics Genes + Pathways (CoxRidge)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="20 LUAD driver genes + 8 Reactome pathway fractions.", eval_t_override=shared_eval_t,
    )
    out_l3 = _cv_late_fusion_cox(
        [X_clin_all, X_omics_all], t_all, e_all, folds_all,
        "L3_all", "L3 — Clinical + Omics Late Fusion (Nested Cox)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Inner-CV OOF risk stacking across clinical and omics branches.", eval_t_override=shared_eval_t,
    )

    calibration_full = {
        k: survival_calibration_at_landmarks(t_all, e_all, m["oof_surv_lm"], LANDMARKS)
        for k, m in [
            ("L0_stage_only", out_stage),
            ("L0_all", out_l0),
            ("L0_all_nll", out_l0_nll),
            ("L0_all_recalibrated", out_l0_recal),
            ("L3_clin_only_meta", out_l3_clin_meta),
            ("L3_all", out_l3),
        ]
    }

    imp_ph = FoldImputerScaler().fit(X_clin_all)
    X_clin_s = imp_ph.transform(X_clin_all)
    ph_clin = proportional_hazards_diagnostic(X_clin_s, t_all, e_all, CoxRidge(penalty=2.0).fit(X_clin_s, t_all, e_all), clin_names)

    # Cohort-Stratified Breakdown
    per_cohort_results = []
    for coh_name in ("TCGA-LUAD", "CPTAC-LUAD"):
        sub = df_prof[df_prof["cohort"] == coh_name].reset_index(drop=True)
        Xc, _ = extract_raw_clinical_matrix(sub)
        Xs = Xc[:, [2, 5]]
        Xg, Xp, _ = extract_omics_feature_matrix(sub)
        Xo = np.hstack([Xg, Xp])
        tc, ec = sub["os_time_days"].to_numpy(float), sub["os_event"].to_numpy(int)
        fc = patient_folds(sub, k=5, seed=seed)
        per_cohort_results.extend([
            _cv_cox_benchmark(Xs, tc, ec, fc, f"L0_stage_{coh_name}", f"L0s — Stage Only ({coh_name})", coh_name, seed=seed)["result"],
            _cv_cox_benchmark(Xc, tc, ec, fc, f"L0_{coh_name}", f"L0 — Clinical ({coh_name})", coh_name, seed=seed)["result"],
            _cv_cox_benchmark(Xo, tc, ec, fc, f"L2_{coh_name}", f"L2 — Omics ({coh_name})", coh_name, seed=seed)["result"],
            _cv_late_fusion_cox([Xc, Xo], tc, ec, fc, f"L3_{coh_name}", f"L3 — Clinical+Omics ({coh_name})", coh_name, seed=seed)["result"],
        ])

    # Cross-Cohort & Dual Independent External Cohorts (OncoSG-LUAD + MSKCC-LUAD 2020)
    is_tcga = (df_prof["cohort"] == "TCGA-LUAD").to_numpy()
    is_cptac = (df_prof["cohort"] == "CPTAC-LUAD").to_numpy()
    X_clin_omics = np.hstack([X_clin_all, X_omics_all])
    cross_cohort: dict[str, Any] = {
        "tcga_to_cptac_stage_only": _clean_ext_dict(_external_transfer_eval(X_stage_all[is_tcga], t_all[is_tcga], e_all[is_tcga], X_stage_all[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed)),
        "tcga_to_cptac_clinical": _clean_ext_dict(_external_transfer_eval(X_clin_all[is_tcga], t_all[is_tcga], e_all[is_tcga], X_clin_all[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed)),
        "tcga_to_cptac_omics": _clean_ext_dict(_external_transfer_eval(X_omics_all[is_tcga], t_all[is_tcga], e_all[is_tcga], X_omics_all[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed)),
        "tcga_to_cptac_combined": _clean_ext_dict(_external_transfer_eval(X_clin_omics[is_tcga], t_all[is_tcga], e_all[is_tcga], X_clin_omics[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed)),
        "cptac_to_tcga_stage_only": _clean_ext_dict(_external_transfer_eval(X_stage_all[is_cptac], t_all[is_cptac], e_all[is_cptac], X_stage_all[is_tcga], t_all[is_tcga], e_all[is_tcga], seed=seed)),
        "cptac_to_tcga_clinical": _clean_ext_dict(_external_transfer_eval(X_clin_all[is_cptac], t_all[is_cptac], e_all[is_cptac], X_clin_all[is_tcga], t_all[is_tcga], e_all[is_tcga], seed=seed)),
        "cptac_to_tcga_combined": _clean_ext_dict(_external_transfer_eval(X_clin_omics[is_cptac], t_all[is_cptac], e_all[is_cptac], X_clin_omics[is_tcga], t_all[is_tcga], e_all[is_tcga], seed=seed)),
    }

    df_onco = load_oncosg_external_cohort()
    if df_onco is not None:
        cross_cohort["independent_oncosg_luad_2020"] = _evaluate_external_cohort(
            "ONCOSG-LUAD", "OncoSG LUAD (Chen et al., Nat Genet 2020) — zero overlap with TCGA/CPTAC",
            df_onco, X_stage_all, X_clin_all, X_omics_all, t_all, e_all, seed=seed,
        )
    df_msk = load_mskcc_external_cohort()
    if df_msk is not None:
        cross_cohort["independent_mskcc_luad_2020"] = _evaluate_external_cohort(
            "MSKCC-LUAD", "MSKCC LUAD (J Thorac Oncol 2020, 604 LUAD patients) — zero overlap with TCGA/CPTAC",
            df_msk, X_stage_all, X_clin_all, X_omics_all, t_all, e_all, seed=seed,
        )

    # Multi-Seed CV Stability + Stage Stratification + Complete-Case
    multi_seed_cv: dict[str, dict[str, Any]] = {}
    seed_oof_c: dict[str, list[float]] = {"L0_stage_only": [], "L0_all": [], "L2_all": [], "L3_all": []}
    for sd in CV_SEEDS:
        f_sd = patient_folds(df_prof, k=5, seed=sd)
        seed_oof_c["L0_stage_only"].append(_cv_cox_benchmark(X_stage_all, t_all, e_all, f_sd, "L0s", "L0s", "Profiled", seed=sd)["result"].c_index_pooled_oof)
        seed_oof_c["L0_all"].append(_cv_cox_benchmark(X_clin_all, t_all, e_all, f_sd, "L0", "L0", "Profiled", seed=sd)["result"].c_index_pooled_oof)
        seed_oof_c["L2_all"].append(_cv_cox_benchmark(X_omics_all, t_all, e_all, f_sd, "L2", "L2", "Profiled", seed=sd)["result"].c_index_pooled_oof)
        seed_oof_c["L3_all"].append(_cv_late_fusion_cox([X_clin_all, X_omics_all], t_all, e_all, f_sd, "L3", "L3", "Profiled", seed=sd)["result"].c_index_pooled_oof)
    for k_m, vals in seed_oof_c.items():
        multi_seed_cv[k_m] = {"seeds": list(CV_SEEDS), "per_seed_pooled_oof_c": vals, "mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals)), 4)}

    stage_strata: dict[str, Any] = {}
    stage_calibration: dict[str, Any] = {}
    for label, mask in (
        ("Stage_I_II", (df_prof["stage_numeric"] <= 2.0).to_numpy()),
        ("Stage_III_IV", (df_prof["stage_numeric"] >= 3.0).to_numpy()),
    ):
        sub = df_prof[mask].reset_index(drop=True)
        Xc_s, _ = extract_raw_clinical_matrix(sub)
        Xg_s, Xp_s, _ = extract_omics_feature_matrix(sub)
        Xo_s = np.hstack([Xg_s, Xp_s])
        ts, es = sub["os_time_days"].to_numpy(float), sub["os_event"].to_numpy(int)
        fs = patient_folds(sub, k=5, seed=seed)
        r0_s = _cv_cox_benchmark(Xc_s, ts, es, fs, f"L0_{label}", f"L0 ({label})", label, seed=seed)
        r2_s = _cv_cox_benchmark(Xo_s, ts, es, fs, f"L2_{label}", f"L2 ({label})", label, seed=seed)
        r3_s = _cv_late_fusion_cox([Xc_s, Xo_s], ts, es, fs, f"L3_{label}", f"L3 ({label})", label, seed=seed)
        stage_strata[label] = [r0_s["result"].model_dump(), r2_s["result"].model_dump(), r3_s["result"].model_dump()]
        stage_calibration[label] = {
            "L0": survival_calibration_at_landmarks(ts, es, r0_s["oof_surv_lm"], LANDMARKS),
            "L3": survival_calibration_at_landmarks(ts, es, r3_s["oof_surv_lm"], LANDMARKS),
        }

    cc_mask = df_prof[["age_years", "sex", "stage_numeric"]].notna().all(axis=1).to_numpy()
    df_cc = df_prof[cc_mask].reset_index(drop=True)
    Xc_cc_full, _ = extract_raw_clinical_matrix(df_cc)
    Xc_cc_3col = Xc_cc_full[:, :3]
    tc_cc, ec_cc = df_cc["os_time_days"].to_numpy(float), df_cc["os_event"].to_numpy(int)
    fc_cc = patient_folds(df_cc, k=5, seed=seed)
    res_cc_3col = _cv_cox_benchmark(Xc_cc_3col, tc_cc, ec_cc, fc_cc, "L0_cc_3col", "L0 Complete-Case (Age/Sex/Stage)", "Complete-Case LUAD", seed=seed)
    res_cc_8col = _cv_cox_benchmark(Xc_cc_full, tc_cc, ec_cc, fc_cc, "L0_cc_8col", "L0 With Pack-Years + Missing Flags", "Complete-Case LUAD", seed=seed)

    # 2. Expanded Matched Real-WSI Sub-Cohort (up to 6 tiles/slide + 3-vs-6 tile & stain-shift tests)
    wsi_mask = (df_prof["has_wsi_features"] == 1).to_numpy()
    df_wsi = df_prof[wsi_mask].reset_index(drop=True)
    Xc_w, _ = extract_raw_clinical_matrix(df_wsi)
    Xv_w = extract_raw_wsi_matrix(df_wsi)
    morph_cols_idx = [i for i, c in enumerate(PATHOLOGY_FEATURES) if c not in ("mean_degree", "edge_len_rel_mean", "large_small_round_contact", "same_class_edge_frac")]
    Xv_morph_only = Xv_w[:, morph_cols_idx]
    Xg_w, Xp_w, _ = extract_omics_feature_matrix(df_wsi)
    Xo_w = np.hstack([Xg_w, Xp_w])
    t_w, e_w = df_wsi["os_time_days"].to_numpy(float), df_wsi["os_event"].to_numpy(int)
    folds_w = patient_folds(df_wsi, k=5, seed=seed)

    l0_w = _cv_cox_benchmark(Xc_w, t_w, e_w, folds_w, "L0_wsi_sub", "L0 — Clinical Only (Matched WSI Subset)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l1a_w = _cv_cox_benchmark(Xv_morph_only, t_w, e_w, folds_w, "L1a_wsi_morph", "L1a — Real WSI Nuclear Morphology (6-Tile Mean)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l1b_w = _cv_cox_benchmark(Xv_w, t_w, e_w, folds_w, "L1b_wsi_graph", "L1b — Real WSI Morphology + Delaunay Graph (6-Tile Mean)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l2_w = _cv_cox_benchmark(Xo_w, t_w, e_w, folds_w, "L2_wsi_sub", "L2 — Omics Genes + Pathways (Matched WSI Subset)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l3_w = _cv_late_fusion_cox([Xc_w, Xv_w, Xo_w], t_w, e_w, folds_w, "L3_wsi", "L3 — Clinical + WSI Graph + Omics Late Fusion", "TCGA-LUAD Real WSI Subset", seed=seed)
    l4_w_res, l4_dropout, r_l4_w = _cv_l4_cross_attention(Xc_w, Xv_w, Xg_w, Xp_w, t_w, e_w, folds_w, seed=seed)

    # 3-tile vs 6-tile ablation on exact same matched WSI patients
    wsi_3tile_df = build_wsi_feature_table(write_graphs=False, max_tiles_per_slide=3)
    df_wsi_3 = df_wsi[["submitter_id"]].merge(wsi_3tile_df, on="submitter_id", how="left")
    Xv_w3 = df_wsi_3[PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)
    l1a_w3 = _cv_cox_benchmark(Xv_w3[:, morph_cols_idx], t_w, e_w, folds_w, "L1a_wsi_3tile", "L1a — Real WSI Morphology (3-Tile Subsample)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l1b_w3 = _cv_cox_benchmark(Xv_w3, t_w, e_w, folds_w, "L1b_wsi_3tile", "L1b — Real WSI + Delaunay Graph (3-Tile Subsample)", "TCGA-LUAD Real WSI Subset", seed=seed)

    # Stain-batch distribution shift check (Light vs Dark Hematoxylin split inside WSI subset)
    hema_col = df_wsi["wsi_hematoxylin_mean"].to_numpy(float)
    med_h = float(np.median(hema_col))
    is_light_h = hema_col <= med_h
    stain_shift_wsi = {
        "median_hematoxylin_cutoff": round(med_h, 4),
        "light_to_dark_L1a": _clean_ext_dict(_external_transfer_eval(Xv_morph_only[is_light_h], t_w[is_light_h], e_w[is_light_h], Xv_morph_only[~is_light_h], t_w[~is_light_h], e_w[~is_light_h], seed=seed)),
        "dark_to_light_L1a": _clean_ext_dict(_external_transfer_eval(Xv_morph_only[~is_light_h], t_w[~is_light_h], e_w[~is_light_h], Xv_morph_only[is_light_h], t_w[is_light_h], e_w[is_light_h], seed=seed)),
        "light_to_dark_L1b": _clean_ext_dict(_external_transfer_eval(Xv_w[is_light_h], t_w[is_light_h], e_w[is_light_h], Xv_w[~is_light_h], t_w[~is_light_h], e_w[~is_light_h], seed=seed)),
        "dark_to_light_L1b": _clean_ext_dict(_external_transfer_eval(Xv_w[~is_light_h], t_w[~is_light_h], e_w[~is_light_h], Xv_w[is_light_h], t_w[is_light_h], e_w[is_light_h], seed=seed)),
    }

    imp_wsi_ph = FoldImputerScaler().fit(Xv_w)
    Xv_w_s = imp_wsi_ph.transform(Xv_w)
    ph_wsi = proportional_hazards_diagnostic(Xv_w_s, t_w, e_w, CoxRidge(penalty=2.0).fit(Xv_w_s, t_w, e_w), PATHOLOGY_FEATURES)

    # 3. Histopathology Validation (MoNuSeg Otsu vs TinyUNet + UNet WSI features + 6-tile variation)
    monuseg_eval = benchmark_monuseg(write=True)
    unet_wsi_df = build_wsi_unet_feature_table(write=True)
    unet_wsi_tiers = []
    if unet_wsi_df is not None:
        df_wsi_u = df_wsi[["submitter_id"]].merge(unet_wsi_df, on="submitter_id", how="left")
        Xv_wu = df_wsi_u[PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)
        l1a_wu = _cv_cox_benchmark(Xv_wu[:, morph_cols_idx], t_w, e_w, folds_w, "L1a_wsi_unet_morph", "L1a — TinyUNet WSI Morphology (No Graph)", "TCGA-LUAD Real WSI Subset", seed=seed)
        l1b_wu = _cv_cox_benchmark(Xv_wu, t_w, e_w, folds_w, "L1b_wsi_unet_graph", "L1b — TinyUNet WSI Morphology + Delaunay Graph", "TCGA-LUAD Real WSI Subset", seed=seed)
        unet_wsi_tiers = [l1a_wu["result"].model_dump(), l1b_wu["result"].model_dump()]

    tile_stain_diag = assess_tile_sampling_and_stain_variation()

    # Paired Bootstrap Comparisons (C-index + 2x2 IBS Confounder Decomposition)
    paired_c_diffs = {
        "full_luad_L0_minus_L0_stage_only": _paired_c_diff(t_all, e_all, out_l0["oof_risk"], out_stage["oof_risk"], seed=seed),
        "full_luad_L3_minus_L0_stage_only": _paired_c_diff(t_all, e_all, out_l3["oof_risk"], out_stage["oof_risk"], seed=seed),
        "full_luad_L3_minus_L0": _paired_c_diff(t_all, e_all, out_l3["oof_risk"], out_l0["oof_risk"], seed=seed),
        "full_luad_L3_minus_L3_clin_only_meta": _paired_c_diff(t_all, e_all, out_l3["oof_risk"], out_l3_clin_meta["oof_risk"], seed=seed),
        "full_luad_L0_minus_L2": _paired_c_diff(t_all, e_all, out_l0["oof_risk"], out_l2["oof_risk"], seed=seed),
        "complete_case_L0_8col_minus_3col": _paired_c_diff(tc_cc, ec_cc, res_cc_8col["oof_risk"], res_cc_3col["oof_risk"], seed=seed),
        "wsi_sub_L1b_graph_minus_L1a_morph": _paired_c_diff(t_w, e_w, l1b_w["oof_risk"], l1a_w["oof_risk"], seed=seed),
        "wsi_sub_L1a_6tile_minus_3tile": _paired_c_diff(t_w, e_w, l1a_w["oof_risk"], l1a_w3["oof_risk"], seed=seed),
        "wsi_sub_L1b_6tile_minus_3tile": _paired_c_diff(t_w, e_w, l1b_w["oof_risk"], l1b_w3["oof_risk"], seed=seed),
        "wsi_sub_L1a_morph_minus_L0_clin": _paired_c_diff(t_w, e_w, l1a_w["oof_risk"], l0_w["oof_risk"], seed=seed),
        "wsi_sub_L3_fusion_minus_L0_clin": _paired_c_diff(t_w, e_w, l3_w["oof_risk"], l0_w["oof_risk"], seed=seed),
        "wsi_sub_L4_xattn_minus_L0_clin": _paired_c_diff(t_w, e_w, r_l4_w, l0_w["oof_risk"], seed=seed),
    }
    paired_ibs_diffs = {
        "full_luad_L3_minus_L0_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l3["oof_surv"], out_l0["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
        "full_luad_L0_recal_minus_L0_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l0_recal["oof_surv"], out_l0["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
        "full_luad_L3_clin_meta_minus_L0_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l3_clin_meta["oof_surv"], out_l0["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
        "full_luad_L3_minus_L3_clin_meta_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l3["oof_surv"], out_l3_clin_meta["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
        "full_luad_L3_minus_L0_recal_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l3["oof_surv"], out_l0_recal["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
        "full_luad_L0_nll_minus_L0_cpen_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l0_nll["oof_surv"], out_l0["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
    }

    # 4. Mechanistic Identifiability & Prior-Predictive Counterfactuals (L5)
    sample_row = df_prof.iloc[0].to_dict()
    p_prior = heuristic_patient_params(sample_row, v0=40.0)
    ident_diag = local_identifiability(v0=40.0, p=p_prior)
    cf_branches = run_counterfactual_laboratory(v0=40.0, center=p_prior, horizon_days=360, n_monte_carlo=50, seed=seed)

    # 5. Simulator-Trained Finite-Horizon Multi-Seed Offline CQL, Ensemble, Behavior-Support FQE & Prior Sensitivity
    ms_cql = multi_seed_cql_benchmark(seeds=CV_SEEDS, n_train=120, n_eval=80, steps=3000, eval_seed=seed + 100)
    ag_obs = ms_cql["agents_seed0"]["observable"]
    ag_orc = ms_cql["agents_seed0"]["oracle"]

    eval_out = evaluate_policies({"observable": ag_obs, "oracle": ag_orc}, n_patients=80, seed=seed + 100)
    policy_summary = {
        pname: {
            "origin": "SIMULATED_MECHANISTIC" if pname in ("MTD", "AT50") else "SIMULATOR_TRAINED",
            "mean_undiscounted_return": round(float(np.mean(pdata["returns"])), 2),
            "mean_restricted_ttp_days": round(float(np.mean(pdata["ttp"])), 1),
            "progression_rate": round(float(np.mean(pdata["progressed"])), 3),
        }
        for pname, pdata in eval_out["results"].items()
    }
    fqe_audit = {
        "observable_cql": {k: ms_cql["summary"]["CQL[observable]"]["per_seed"][0][k] for k in ("fqe_mean_predicted_v0", "true_mc_mean_discounted_return", "fqe_mae")},
        "oracle_cql": {k: ms_cql["summary"]["CQL[oracle]"]["per_seed"][0][k] for k in ("fqe_mean_predicted_v0", "true_mc_mean_discounted_return", "fqe_mae")},
    }
    prior_sens = prior_distribution_sensitivity({"observable": ag_obs, "oracle": ag_orc}, n_patients=60, seed=seed + 700)

    p_killer_a = heuristic_patient_params({"stage_numeric": 1.0}, v0=40.0).model_copy(update={"R0_fraction": 0.05})
    p_killer_b = heuristic_patient_params({"stage_numeric": 1.0}, v0=40.0).model_copy(update={"R0_fraction": 0.35})
    killer_exp = {
        "origin": "SIMULATOR_TRAINED",
        "description": "Two simulated patients with identical V0=40 cm^3 and divergent R0 (5% vs 35%). Compares observable CQL (blind to R) vs oracle CQL (observes R).",
        "patient_A_5pct_R0": {
            "MTD": {k: round(float(v), 2) for k, v in zip(["return", "ttp"], [rollout(40.0, p_killer_a, lambda s, o: 4, "observable").ret, rollout(40.0, p_killer_a, lambda s, o: 4, "observable").ttp_days])},
            "CQL_observable": {"return": round(rollout(40.0, p_killer_a, ag_obs.chooser(), "observable").ret, 2), "ttp_days": rollout(40.0, p_killer_a, ag_obs.chooser(), "observable").ttp_days},
            "CQL_oracle": {"return": round(rollout(40.0, p_killer_a, ag_orc.chooser(), "oracle").ret, 2), "ttp_days": rollout(40.0, p_killer_a, ag_orc.chooser(), "oracle").ttp_days},
        },
        "patient_B_35pct_R0": {
            "MTD": {k: round(float(v), 2) for k, v in zip(["return", "ttp"], [rollout(40.0, p_killer_b, lambda s, o: 4, "observable").ret, rollout(40.0, p_killer_b, lambda s, o: 4, "observable").ttp_days])},
            "CQL_observable": {"return": round(rollout(40.0, p_killer_b, ag_obs.chooser(), "observable").ret, 2), "ttp_days": rollout(40.0, p_killer_b, ag_obs.chooser(), "observable").ttp_days},
            "CQL_oracle": {"return": round(rollout(40.0, p_killer_b, ag_orc.chooser(), "oracle").ret, 2), "ttp_days": rollout(40.0, p_killer_b, ag_orc.chooser(), "oracle").ttp_days},
        },
    }

    # 6. Conformal Calibration Stress-Test (Synthetic Drift Demonstration — NOT Real Oncology Coverage)
    rng_c = np.random.default_rng(seed)
    y_cal = rng_c.normal(0.0, 1.0, size=200)
    y_exch = rng_c.normal(0.0, 1.0, size=200)
    y_shift = rng_c.normal(0.8, 1.2, size=200)
    cqr_unw = WeightedSplitConformal(alpha=0.10, lambda_temp=0.0).fit(y_cal, np.full(200, -1.0), np.full(200, 1.0))
    cov_exch, w_exch = cqr_unw.coverage(y_exch, np.full(200, -1.0), np.full(200, 1.0))
    cov_shift, w_shift = cqr_unw.coverage(y_shift, np.full(200, -1.0), np.full(200, 1.0))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment_id": "EXP-ATHENA-PHASE2-REMEDIATED",
        "phase_tag": "phase2.4-external-validation-calibration-rl",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": load_raw_manifest_sha256(),
        "reproducibility_freeze": {
            "primary_seed": seed,
            "cv_seeds": list(CV_SEEDS),
            "cox_penalty_grid": list(PENALTY_GRID),
            "cql_hyperparams": {"n_train_patients": 120, "n_eval_patients": 80, "steps": 3000, "alpha_cql": 1.0, "gamma": 0.97, "lr": 1e-3, "batch": 256, "polyak_tau": 0.02, "finite_horizon_terminal_at_k25": True, "state_includes_time_remaining": True},
            "runtime_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "scikit_image": skimage.__version__,
                "torch": torch.__version__,
            },
            "manifest_integrity": manifest_audit,
            "crosswalk_reconciliation": crosswalk_reconciliation,
            "legacy_artifacts_removed_on_branch": [
                "data/raw/uci_wdbc_real_cellular_morphometry.csv",
                "data/processed/real_longitudinal_trajectories.csv",
            ],
        },
        "cohort_summary": {
            "total_patients": len(df),
            "profiled_omics_patients": len(df_prof),
            "real_wsi_matched_patients": len(df_wsi),
            "cohorts": df["cohort"].value_counts().to_dict(),
            "missingness": miss_df.to_dict(orient="records"),
            "gdc_treatment_episodes_count": len(ep_df),
            "gdc_treatment_episodes_note": "GDC treatment logs contain agent/start/end metadata without per-cycle tumour burden; unsuitable for offline RL.",
        },
        "survival_benchmarks_full_luad": [
            m["result"].model_dump()
            for m in [out_stage, out_l0, out_l0_nll, out_l0_recal, out_l3_clin_meta, out_l2, out_l3]
        ],
        "survival_benchmarks_per_cohort": [m.model_dump() for m in per_cohort_results],
        "external_cross_cohort_generalization": cross_cohort,
        "survival_benchmarks_matched_real_wsi": {
            "tiers": [l0_w["result"].model_dump(), l1a_w["result"].model_dump(), l1b_w["result"].model_dump(), l2_w["result"].model_dump(), l3_w["result"].model_dump(), l4_w_res.model_dump()],
            "three_tile_subsample_tiers": [l1a_w3["result"].model_dump(), l1b_w3["result"].model_dump()],
            "learned_unet_wsi_tiers": unet_wsi_tiers,
            "stain_batch_transfer_sensitivity": stain_shift_wsi,
            "l4_modality_dropout_ablation": l4_dropout,
        },
        "statistical_verification": {
            "paired_bootstrap_c_index_differences": paired_c_diffs,
            "paired_bootstrap_ibs_differences": paired_ibs_diffs,
            "landmark_calibration_full_luad": calibration_full,
            "exploratory_schoenfeld_diagnostics": {
                "L0_clinical_full_luad": ph_clin,
                "L1b_wsi_graph_subset": ph_wsi,
            },
        },
        "cohort_sensitivity_analysis": {
            "multi_seed_5fold_cv_stability": multi_seed_cv,
            "stage_stratified_benchmarks": stage_strata,
            "stage_stratified_landmark_calibration": stage_calibration,
            "complete_case_vs_missingness_indicators": {
                "n_complete_case_age_sex_stage": len(df_cc),
                "models": [res_cc_3col["result"].model_dump(), res_cc_8col["result"].model_dump()],
            },
        },
        "histopathology_validation": {
            "monuseg_2018_benchmark": {k: v for k, v in monuseg_eval.items() if k != "per_slide_raw"},
            "tcga_luad_tile_sampling_and_stain_variation": tile_stain_diag,
        },
        "mechanistic_identifiability_audit": {
            "origin": "PRIOR_HEURISTIC",
            "warning": "Large condition number indicates parameters cannot be uniquely identified from total burden alone.",
            "svd_diagnostic": ident_diag,
            "sample_counterfactuals": [b.model_dump() for b in cf_branches],
        },
        "simulator_rl_benchmark": {
            "origin": "SIMULATOR_TRAINED",
            "policy_comparison": policy_summary,
            "fqe_off_policy_evaluation": fqe_audit,
            "killer_experiment": killer_exp,
            "multi_seed_stability_and_uncertainty": {k: v for k, v in ms_cql.items() if k != "agents_seed0"},
            "prior_distribution_sensitivity": prior_sens,
        },
        "conformal_synthetic_stress_test": {
            "origin": "SYNTHETIC_SANITY_CHECK",
            "note": "Real longitudinal oncology trajectories are absent; this tests WeightedSplitConformal under synthetic exchangeability vs covariate shift.",
            "target_coverage": 0.90,
            "exchangeable_coverage": round(cov_exch, 4),
            "shifted_distribution_coverage": round(cov_shift, 4),
            "interval_width": round(w_exch, 4),
        },
    }
    manifest_path = save_run_manifest(
        run_manifest,
        metrics={
            "n_profiled_patients": int(len(df_prof)),
            "L3_oof_c": out_l3["result"].c_index_pooled_oof,
            "L0_nll_oof_c": out_l0_nll["result"].c_index_pooled_oof,
        },
    )
    report["governance_run_manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    (ARTIFACTS_DIR / "ablation_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_cards(report)
    return report
