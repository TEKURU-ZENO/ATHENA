"""ATHENA Engine VIII (Phase 2.3 — Evaluation Hardening & Scientific Validity):
Independent Ablation Benchmarks, Stage/Cohort Baselines, Landmark Calibration,
Histopathology Validation (MoNuSeg Otsu vs TinyUNet + GT Graph Agreement),
External Independent Cohort Validation (OncoSG-LUAD), Identifiability & Finite-Horizon Multi-Seed RL.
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
from athena_contracts import SurvivalModelResult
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


def _select_cox_penalty(X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, seed: int) -> float:
    """Inner 3-fold stratified CV inside the outer training fold to pick L2 Cox penalty."""
    rng = np.random.default_rng(seed)
    inner_f = np.empty(len(t_tr), dtype=np.int64)
    for ev in (0, 1):
        idx = np.where(e_tr == ev)[0]
        rng.shuffle(idx)
        inner_f[idx] = np.arange(len(idx)) % 3

    best_pen, best_c = PENALTY_GRID[1], -1.0
    for pen in PENALTY_GRID:
        oof = np.zeros(len(t_tr), dtype=np.float64)
        for k in range(3):
            m_tr = inner_f != k
            m_va = inner_f == k
            imp = FoldImputerScaler().fit(X_tr[m_tr])
            mdl = CoxRidge(penalty=pen).fit(imp.transform(X_tr[m_tr]), t_tr[m_tr], e_tr[m_tr])
            oof[m_va] = mdl.predict_risk(imp.transform(X_tr[m_va]))
        c = concordance_index(t_tr, oof, e_tr)
        if np.isfinite(c) and c > best_c:
            best_c, best_pen = c, pen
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
) -> dict[str, Any]:
    """Run 5-fold patient-level CV returning result, OOF risk, OOF IBS survival grid, and landmark surv."""
    n_folds = int(folds.max()) + 1
    eval_t = eval_t_override if eval_t_override is not None else _ibs_eval_grid(t, e)
    oof_risk = np.zeros(len(t), dtype=np.float64)
    oof_surv = np.zeros((len(t), len(eval_t)), dtype=np.float64)
    oof_surv_lm = np.zeros((len(t), len(LANDMARKS)), dtype=np.float64)
    fold_cs = []

    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        pen = _select_cox_penalty(X_raw[tr], t[tr], e[tr], seed=seed + f)
        imp = FoldImputerScaler().fit(X_raw[tr])
        X_tr_s = imp.transform(X_raw[tr])
        X_te_s = imp.transform(X_raw[te])
        mdl = CoxRidge(penalty=pen).fit(X_tr_s, t[tr], e[tr])
        r_tr = mdl.predict_risk(X_tr_s)
        r_te = mdl.predict_risk(X_te_s)
        sd = max(1e-6, float(np.std(r_tr)))
        oof_risk[te] = (r_te - np.mean(r_tr)) / sd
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
        "Trained with Cox partial likelihood inside each CV fold; small N=47 makes deep cross-attention prone to overfitting.",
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
) -> dict[str, Any]:
    pen = _select_cox_penalty(X_tr, t_tr, e_tr, seed=seed)
    imp = FoldImputerScaler().fit(X_tr)
    X_tr_s = imp.transform(X_tr)
    X_te_s = imp.transform(X_te)
    mdl = CoxRidge(penalty=pen).fit(X_tr_s, t_tr, e_tr)
    pred_te = mdl.predict_risk(X_te_s)
    c_val = concordance_index(t_te, pred_te, e_te)
    uno_c = uno_c_index(t_te, pred_te, e_te)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t_te[idx], pred_te[idx], e_te[idx]), len(t_te), n_boot=500, seed=seed)
    uno_lo, uno_hi = bootstrap_ci(lambda idx: uno_c_index(t_te[idx], pred_te[idx], e_te[idx]), len(t_te), n_boot=300, seed=seed)
    eval_t = _ibs_eval_grid(t_te, e_te)
    surv_te = mdl.predict_survival(X_te_s, eval_t)
    ibs_res = integrated_brier_score(t_te, e_te, surv_te, eval_t)
    td_auc = time_dependent_auc_with_ci(t_te, pred_te, e_te, n_boot=250, seed=seed)
    out = {
        "n_train": int(len(t_tr)),
        "n_test": int(len(t_te)),
        "events_test": int(e_te.sum()),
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
    }
    if include_calibration:
        surv_lm = mdl.predict_survival(X_te_s, LANDMARKS)
        out["landmark_calibration_1y_2y_3y"] = survival_calibration_at_landmarks(t_te, e_te, surv_lm, LANDMARKS)
    return out


def _paired_c_diff(t: np.ndarray, e: np.ndarray, risk_a: np.ndarray, risk_b: np.ndarray, seed: int) -> dict[str, Any]:
    return paired_bootstrap_difference(
        lambda idx: concordance_index(t[idx], risk_a[idx], e[idx]),
        lambda idx: concordance_index(t[idx], risk_b[idx], e[idx]),
        len(t),
        n_boot=2000,
        seed=seed,
    )


def _write_cards(report: dict[str, Any]) -> None:
    """Write machine-readable Model Card and Experiment Card (Phase 2.3 P2)."""
    fz = report["reproducibility_freeze"]
    full = {m["tier_id"]: m for m in report["survival_benchmarks_full_luad"]}
    mono = report["histopathology_validation"]["monuseg_2018_benchmark"]
    rl_ms = report["simulator_rl_benchmark"]["multi_seed_stability_and_uncertainty"]

    model_card = {
        "schema_version": "1.0.0",
        "platform": "ATHENA Phase 2.3",
        "intended_use": "Research prototype for evaluating multimodal oncology representations, identifiability, and simulator-trained offline RL under partial observability.",
        "prohibited_uses": [
            "Clinical treatment recommendation or individual patient prognosis.",
            "Inferring in-vivo clonal parameters without longitudinal tumour burden measurements.",
        ],
        "models": [
            {
                "name": "L0_stage_only / L0_all / L3_all Survival CoxRidge",
                "origin": "OBSERVED_EXTERNAL",
                "training_population": "TCGA-LUAD (n=301, 105 events) + CPTAC-LUAD (n=206 profiled, 57 events); pooled N=507, 162 events.",
                "external_test_populations": ["TCGA <-> CPTAC cross-cohort", "OncoSG LUAD 2020 (n=302 sequenced)"],
                "observed_performance": {
                    "L0_stage_only_oof_c": full["L0_stage_only"]["c_index_pooled_oof"],
                    "L0_all_oof_c": full["L0_all"]["c_index_pooled_oof"],
                    "L3_all_oof_c": full["L3_all"]["c_index_pooled_oof"],
                    "L3_minus_L0_delta_c": report["statistical_verification"]["paired_bootstrap_c_index_differences"]["full_luad_L3_minus_L0"],
                },
                "known_limitations": [
                    "Adding 20-gene + pathway omics did not statistically improve Harrell's C-index over clinical covariates.",
                    "Discrimination drops sharply inside Stage III-IV (clinical signal heavily stage-driven).",
                ],
            },
            {
                "name": "WSI Nuclei + Delaunay Spatial Graph Pipeline (Otsu+Watershed & TinyNucleiUNet)",
                "origin": "DERIVED_FROM_OBSERVED",
                "training_population": "Otsu+watershed: unsupervised. TinyNucleiUNet: MoNuSeg 2018 train split (37 slides).",
                "evaluation_populations": ["MoNuSeg 2018 test split (14 slides, 6697 GT nuclei)", "TCGA-LUAD matched WSI subset (n=47, 19 events)"],
                "observed_performance": {
                    "monuseg_otsu_summary": mono.get("raw_otsu_watershed_summary"),
                    "monuseg_unet_summary": mono.get("learned_tiny_unet_summary"),
                },
                "known_limitations": [
                    "Heuristic cell classes (small_round/large/elongated) are size/shape proxies without IHC labels.",
                    "Matched TCGA-LUAD WSI survival subset is small (N=47, 19 events); no significant gain from Delaunay graphs over morphology.",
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
                    "High cross-seed action disagreement indicates action-level policy instability despite consistent TTP ordering.",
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
            "python scripts/run_experiment.py",
            "python -m pytest -p no:langsmith -p no:logfire -v",
        ],
    }
    (ARTIFACTS_DIR / "model_card.json").write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "experiment_card.json").write_text(json.dumps(experiment_card, indent=2), encoding="utf-8")


def run_full_phase2_benchmark(seed: int = 42) -> dict[str, Any]:
    """Run the complete, audited Phase 2.3 benchmark & evaluation hardening suite."""
    manifest_audit = verify_full_manifest_integrity()
    df = build_harmonized_real_cohorts(write=True)
    crosswalk_reconciliation = verify_crosswalk_and_exclusions()
    miss_df = missingness_report(df)
    ep_df = treatment_episodes(df)

    # 1. Full Profiled LUAD Survival Benchmarks (including Stage-Only baseline)
    prof_mask = df["omics_profiled"].to_numpy(dtype=bool)
    df_prof = df[prof_mask].reset_index(drop=True)
    X_clin_all, clin_names = extract_raw_clinical_matrix(df_prof)
    X_stage_all = X_clin_all[:, [2, 5]]  # stage_numeric + miss_stage
    X_gene_all, X_path_all, _ = extract_omics_feature_matrix(df_prof)
    X_omics_all = np.hstack([X_gene_all, X_path_all])
    t_all = df_prof["os_time_days"].to_numpy(dtype=np.float64)
    e_all = df_prof["os_event"].to_numpy(dtype=np.int64)
    folds_all = patient_folds(df_prof, k=5, seed=seed)
    shared_eval_t = _ibs_eval_grid(t_all, e_all)

    out_stage = _cv_cox_benchmark(
        X_stage_all, t_all, e_all, folds_all,
        "L0_stage_only", "L0s — Stage Only (CoxRidge)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="AJCC pathologic stage + miss_stage only; isolates stage contribution.",
        eval_t_override=shared_eval_t,
    )
    out_l0 = _cv_cox_benchmark(
        X_clin_all, t_all, e_all, folds_all,
        "L0_all", "L0 — Clinical Tabular (CoxRidge)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Observed age, sex, stage, pack-years + missingness flags; fold-internal imputation.",
        eval_t_override=shared_eval_t,
    )
    out_l2 = _cv_cox_benchmark(
        X_omics_all, t_all, e_all, folds_all,
        "L2_all", "L2 — Omics Genes + Pathways (CoxRidge)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="20 LUAD driver genes + 8 Reactome pathway fractions from cBioPortal.",
        eval_t_override=shared_eval_t,
    )
    out_l3 = _cv_late_fusion_cox(
        [X_clin_all, X_omics_all], t_all, e_all, folds_all,
        "L3_all", "L3 — Clinical + Omics Late Fusion (Nested Cox)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Inner-CV OOF risk stacking across clinical and omics branches.",
        eval_t_override=shared_eval_t,
    )

    # Landmark Calibration (1y, 2y, 3y) on full cohort
    calibration_full = {
        "L0_stage_only": survival_calibration_at_landmarks(t_all, e_all, out_stage["oof_surv_lm"], LANDMARKS),
        "L0_all": survival_calibration_at_landmarks(t_all, e_all, out_l0["oof_surv_lm"], LANDMARKS),
        "L3_all": survival_calibration_at_landmarks(t_all, e_all, out_l3["oof_surv_lm"], LANDMARKS),
    }

    # Exploratory Schoenfeld Correlation Check on L0 Clinical
    imp_ph = FoldImputerScaler().fit(X_clin_all)
    X_clin_s = imp_ph.transform(X_clin_all)
    mdl_ph = CoxRidge(penalty=2.0).fit(X_clin_s, t_all, e_all)
    ph_clin = proportional_hazards_diagnostic(X_clin_s, t_all, e_all, mdl_ph, clin_names)

    # Cohort-Stratified Breakdown (TCGA-LUAD vs CPTAC-LUAD, including Stage-Only inside each cohort)
    per_cohort_results = []
    for coh_name in ("TCGA-LUAD", "CPTAC-LUAD"):
        sub = df_prof[df_prof["cohort"] == coh_name].reset_index(drop=True)
        Xc, _ = extract_raw_clinical_matrix(sub)
        Xs = Xc[:, [2, 5]]
        Xg, Xp, _ = extract_omics_feature_matrix(sub)
        Xo = np.hstack([Xg, Xp])
        tc, ec = sub["os_time_days"].to_numpy(float), sub["os_event"].to_numpy(int)
        fc = patient_folds(sub, k=5, seed=seed)
        rs = _cv_cox_benchmark(Xs, tc, ec, fc, f"L0_stage_{coh_name}", f"L0s — Stage Only ({coh_name})", coh_name, seed=seed)["result"]
        r0 = _cv_cox_benchmark(Xc, tc, ec, fc, f"L0_{coh_name}", f"L0 — Clinical ({coh_name})", coh_name, seed=seed)["result"]
        r2 = _cv_cox_benchmark(Xo, tc, ec, fc, f"L2_{coh_name}", f"L2 — Omics ({coh_name})", coh_name, seed=seed)["result"]
        r3 = _cv_late_fusion_cox([Xc, Xo], tc, ec, fc, f"L3_{coh_name}", f"L3 — Clinical+Omics ({coh_name})", coh_name, seed=seed)["result"]
        per_cohort_results.extend([rs, r0, r2, r3])

    # Cross-Cohort Generalization (TCGA <-> CPTAC + genuinely independent OncoSG-LUAD 2020)
    is_tcga = (df_prof["cohort"] == "TCGA-LUAD").to_numpy()
    is_cptac = (df_prof["cohort"] == "CPTAC-LUAD").to_numpy()
    X_clin_omics = np.hstack([X_clin_all, X_omics_all])
    cross_cohort: dict[str, Any] = {
        "tcga_to_cptac_stage_only": _external_transfer_eval(X_stage_all[is_tcga], t_all[is_tcga], e_all[is_tcga], X_stage_all[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed),
        "tcga_to_cptac_clinical": _external_transfer_eval(X_clin_all[is_tcga], t_all[is_tcga], e_all[is_tcga], X_clin_all[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed),
        "tcga_to_cptac_omics": _external_transfer_eval(X_omics_all[is_tcga], t_all[is_tcga], e_all[is_tcga], X_omics_all[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed),
        "tcga_to_cptac_combined": _external_transfer_eval(X_clin_omics[is_tcga], t_all[is_tcga], e_all[is_tcga], X_clin_omics[is_cptac], t_all[is_cptac], e_all[is_cptac], seed=seed),
        "cptac_to_tcga_stage_only": _external_transfer_eval(X_stage_all[is_cptac], t_all[is_cptac], e_all[is_cptac], X_stage_all[is_tcga], t_all[is_tcga], e_all[is_tcga], seed=seed),
        "cptac_to_tcga_clinical": _external_transfer_eval(X_clin_all[is_cptac], t_all[is_cptac], e_all[is_cptac], X_clin_all[is_tcga], t_all[is_tcga], e_all[is_tcga], seed=seed),
        "cptac_to_tcga_combined": _external_transfer_eval(X_clin_omics[is_cptac], t_all[is_cptac], e_all[is_cptac], X_clin_omics[is_tcga], t_all[is_tcga], e_all[is_tcga], seed=seed),
    }

    df_onco = load_oncosg_external_cohort()
    if df_onco is not None:
        df_onco_p = df_onco[df_onco["omics_profiled"] == 1].reset_index(drop=True)
        Xc_on, _ = extract_raw_clinical_matrix(df_onco_p)
        Xs_on = Xc_on[:, [2, 5]]
        Xg_on, Xp_on, _ = extract_omics_feature_matrix(df_onco_p)
        Xo_on = np.hstack([Xg_on, Xp_on])
        Xco_on = np.hstack([Xc_on, Xo_on])
        t_on, e_on = df_onco_p["os_time_days"].to_numpy(float), df_onco_p["os_event"].to_numpy(int)
        cross_cohort["independent_oncosg_luad_2020"] = {
            "cohort_description": "OncoSG LUAD (Chen et al., Nat Genet 2020) — zero patient overlap with TCGA/CPTAC",
            "train_cohort": "TCGA-LUAD + CPTAC-LUAD (N=507)",
            "stage_only": _external_transfer_eval(X_stage_all, t_all, e_all, Xs_on, t_on, e_on, seed=seed, include_calibration=True),
            "clinical": _external_transfer_eval(X_clin_all, t_all, e_all, Xc_on, t_on, e_on, seed=seed, include_calibration=True),
            "omics": _external_transfer_eval(X_omics_all, t_all, e_all, Xo_on, t_on, e_on, seed=seed, include_calibration=False),
            "combined": _external_transfer_eval(X_clin_omics, t_all, e_all, Xco_on, t_on, e_on, seed=seed, include_calibration=True),
        }

    # Multi-Seed CV Stability + Stage Stratification (with Uno/AUC CIs + Calibration) + Complete-Case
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

    # 2. Matched Real-WSI + Omics + Clinical Sub-Cohort (Otsu+Watershed AND Learned TinyNucleiUNet)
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
    l1a_w = _cv_cox_benchmark(Xv_morph_only, t_w, e_w, folds_w, "L1a_wsi_morph", "L1a — Real WSI Nuclear Morphology (No Graph)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l1b_w = _cv_cox_benchmark(Xv_w, t_w, e_w, folds_w, "L1b_wsi_graph", "L1b — Real WSI Morphology + Delaunay Spatial Graph", "TCGA-LUAD Real WSI Subset", seed=seed)
    l2_w = _cv_cox_benchmark(Xo_w, t_w, e_w, folds_w, "L2_wsi_sub", "L2 — Omics Genes + Pathways (Matched WSI Subset)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l3_w = _cv_late_fusion_cox([Xc_w, Xv_w, Xo_w], t_w, e_w, folds_w, "L3_wsi", "L3 — Clinical + WSI Graph + Omics Late Fusion", "TCGA-LUAD Real WSI Subset", seed=seed)
    l4_w_res, l4_dropout, r_l4_w = _cv_l4_cross_attention(Xc_w, Xv_w, Xg_w, Xp_w, t_w, e_w, folds_w, seed=seed)

    # Exploratory PH check on WSI subset (n_events=19)
    imp_wsi_ph = FoldImputerScaler().fit(Xv_w)
    Xv_w_s = imp_wsi_ph.transform(Xv_w)
    ph_wsi = proportional_hazards_diagnostic(Xv_w_s, t_w, e_w, CoxRidge(penalty=2.0).fit(Xv_w_s, t_w, e_w), PATHOLOGY_FEATURES)

    # 3. Histopathology Validation (MoNuSeg Otsu vs Learned TinyUNet + GT Spatial Graph Agreement + Tile/Stain Sensitivity)
    monuseg_eval = benchmark_monuseg(write=True)
    unet_wsi_df = build_wsi_unet_feature_table()
    unet_wsi_tiers = []
    if unet_wsi_df is not None:
        df_wsi_u = df_wsi[["submitter_id"]].merge(unet_wsi_df, on="submitter_id", how="left")
        Xv_wu = df_wsi_u[PATHOLOGY_FEATURES].to_numpy(dtype=np.float64)
        l1a_wu = _cv_cox_benchmark(Xv_wu[:, morph_cols_idx], t_w, e_w, folds_w, "L1a_wsi_unet_morph", "L1a — TinyUNet WSI Morphology (No Graph)", "TCGA-LUAD Real WSI Subset", seed=seed)
        l1b_wu = _cv_cox_benchmark(Xv_wu, t_w, e_w, folds_w, "L1b_wsi_unet_graph", "L1b — TinyUNet WSI Morphology + Delaunay Graph", "TCGA-LUAD Real WSI Subset", seed=seed)
        unet_wsi_tiers = [l1a_wu["result"].model_dump(), l1b_wu["result"].model_dump()]

    tile_stain_diag = assess_tile_sampling_and_stain_variation()

    # Paired bootstrap comparisons (C-index AND IBS)
    paired_c_diffs = {
        "full_luad_L0_minus_L0_stage_only": _paired_c_diff(t_all, e_all, out_l0["oof_risk"], out_stage["oof_risk"], seed=seed),
        "full_luad_L3_minus_L0_stage_only": _paired_c_diff(t_all, e_all, out_l3["oof_risk"], out_stage["oof_risk"], seed=seed),
        "full_luad_L3_minus_L0": _paired_c_diff(t_all, e_all, out_l3["oof_risk"], out_l0["oof_risk"], seed=seed),
        "full_luad_L0_minus_L2": _paired_c_diff(t_all, e_all, out_l0["oof_risk"], out_l2["oof_risk"], seed=seed),
        "complete_case_L0_8col_minus_3col": _paired_c_diff(tc_cc, ec_cc, res_cc_8col["oof_risk"], res_cc_3col["oof_risk"], seed=seed),
        "wsi_sub_L1b_graph_minus_L1a_morph": _paired_c_diff(t_w, e_w, l1b_w["oof_risk"], l1a_w["oof_risk"], seed=seed),
        "wsi_sub_L1a_morph_minus_L0_clin": _paired_c_diff(t_w, e_w, l1a_w["oof_risk"], l0_w["oof_risk"], seed=seed),
        "wsi_sub_L3_fusion_minus_L0_clin": _paired_c_diff(t_w, e_w, l3_w["oof_risk"], l0_w["oof_risk"], seed=seed),
        "wsi_sub_L4_xattn_minus_L0_clin": _paired_c_diff(t_w, e_w, r_l4_w, l0_w["oof_risk"], seed=seed),
    }
    paired_ibs_diffs = {
        "full_luad_L3_minus_L0_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l3["oof_surv"], out_l0["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
        "full_luad_L0_minus_L0_stage_only_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l0["oof_surv"], out_stage["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
        "full_luad_L3_minus_L0_stage_only_ibs": paired_bootstrap_ibs_difference(t_all, e_all, out_l3["oof_surv"], out_stage["oof_surv"], shared_eval_t, n_boot=800, seed=seed),
    }

    # 4. Mechanistic Identifiability & Prior-Predictive Counterfactuals (L5)
    sample_row = df_prof.iloc[0].to_dict()
    p_prior = heuristic_patient_params(sample_row, v0=40.0)
    ident_diag = local_identifiability(v0=40.0, p=p_prior)
    cf_branches = run_counterfactual_laboratory(v0=40.0, center=p_prior, horizon_days=360, n_monte_carlo=50, seed=seed)

    # 5. Simulator-Trained Finite-Horizon Multi-Seed Offline CQL, Prior Sensitivity & FQE Audit
    ms_cql = multi_seed_cql_benchmark(seeds=CV_SEEDS, n_train=120, n_eval=80, steps=3000, eval_seed=seed + 100)
    ag_obs = ms_cql["agents_seed0"]["observable"]
    ag_orc = ms_cql["agents_seed0"]["oracle"]

    from athena_rl import evaluate_policies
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
        "phase_tag": "phase2.3-evaluation-hardening",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": load_raw_manifest_sha256(),
        "reproducibility_freeze": {
            "primary_seed": seed,
            "cv_seeds": list(CV_SEEDS),
            "cox_penalty_grid": list(PENALTY_GRID),
            "cql_hyperparams": {"n_train_patients": 120, "n_eval_patients": 80, "steps": 3000, "alpha_cql": 1.0, "gamma": 0.97, "lr": 1e-3, "batch": 256, "finite_horizon_terminal_at_k25": True, "state_includes_time_remaining": True},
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
        "survival_benchmarks_full_luad": [m["result"].model_dump() for m in [out_stage, out_l0, out_l2, out_l3]],
        "survival_benchmarks_per_cohort": [m.model_dump() for m in per_cohort_results],
        "external_cross_cohort_generalization": cross_cohort,
        "survival_benchmarks_matched_real_wsi": {
            "tiers": [l0_w["result"].model_dump(), l1a_w["result"].model_dump(), l1b_w["result"].model_dump(), l2_w["result"].model_dump(), l3_w["result"].model_dump(), l4_w_res.model_dump()],
            "learned_unet_wsi_tiers": unet_wsi_tiers,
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
    (ARTIFACTS_DIR / "ablation_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_cards(report)
    return report
