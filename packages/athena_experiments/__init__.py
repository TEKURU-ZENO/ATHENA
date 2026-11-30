"""ATHENA Engine VIII (Phase 2): Independent Ablation Benchmarks, Identifiability & Simulator RL Audit.

Implements ATHENA-103, ATHENA-104, and ATHENA-105:
1. Real-Data Survival Benchmarks (OS endpoint; 5-fold stratified patient-level CV, fold-internal
   imputation/scaling, nested L2 penalty selection, pooled OOF C-index + 95% bootstrap CI):
   - Full LUAD cohort (TCGA-LUAD + CPTAC-LUAD) and per-cohort runs: L0 Clinical, L2 Omics, L3 Late Fusion
   - External cross-cohort generalization: TCGA-LUAD -> CPTAC-LUAD and CPTAC-LUAD -> TCGA-LUAD
   - Matched real-WSI sub-cohort (TCGA-LUAD patients with full-res H&E tiles & Delaunay graphs):
     L0 Clinical vs L1a WSI Morphology vs L1b WSI + Delaunay Spatial Graph vs L2 Omics vs L3 Late Fusion
     vs L4 Genomic-Guided Cross-Attention (with missing-modality ablation).
2. Mechanistic Simulator & Identifiability Audit (PRIOR_HEURISTIC / SIMULATED_MECHANISTIC):
   - SVD Jacobian local identifiability diagnostic (`local_identifiability`)
   - Counterfactual branching with common random numbers (`run_counterfactual_laboratory`)
3. Simulator-Trained Offline CQL & FQE Audit (SIMULATOR_TRAINED):
   - GDC `treatment_episodes` audit documenting absence of longitudinal burden measurements
   - CQL[observable] vs CQL[oracle] vs MTD vs AT50 on held-out simulated patients
   - Fitted Q-Evaluation (FQE) vs true Monte Carlo discounted return comparison
   - Simulator Killer Experiment (V0=40, R0=5% vs 35%).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from athena_contracts import SurvivalModelResult
from athena_core import CoxRidge, WeightedSplitConformal, bootstrap_ci, concordance_index
from athena_data import (
    PROCESSED_DIR,
    ROOT,
    build_harmonized_real_cohorts,
    load_raw_manifest_sha256,
    missingness_report,
    patient_folds,
    treatment_episodes,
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
    CQLAgent,
    build_simulator_dataset,
    discounted,
    evaluate_policies,
    fitted_q_evaluation,
    rollout,
)
from athena_simulation import (
    heuristic_patient_params,
    local_identifiability,
    run_counterfactual_laboratory,
)
from athena_vision import PATHOLOGY_FEATURES

ARTIFACTS_DIR = ROOT / "artifacts"
PENALTY_GRID = (0.5, 2.0, 8.0, 25.0)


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
) -> tuple[SurvivalModelResult, np.ndarray]:
    """Run 5-fold patient-level CV with fold-internal imputation/scaling and inner-CV penalty selection."""
    n_folds = int(folds.max()) + 1
    oof_risk = np.zeros(len(t), dtype=np.float64)
    fold_cs = []

    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        pen = _select_cox_penalty(X_raw[tr], t[tr], e[tr], seed=seed + f)
        imp = FoldImputerScaler().fit(X_raw[tr])
        mdl = CoxRidge(penalty=pen).fit(imp.transform(X_raw[tr]), t[tr], e[tr])
        # Z-score OOF predictions per fold before pooling so scales are comparable across folds
        r_tr = mdl.predict_risk(imp.transform(X_raw[tr]))
        r_te = mdl.predict_risk(imp.transform(X_raw[te]))
        sd = max(1e-6, float(np.std(r_tr)))
        oof_risk[te] = (r_te - np.mean(r_tr)) / sd
        c_f = concordance_index(t[te], r_te, e[te])
        if np.isfinite(c_f):
            fold_cs.append(c_f)

    pooled_c = concordance_index(t, oof_risk, e)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t[idx], oof_risk[idx], e[idx]), len(t), n_boot=500, seed=seed)

    res = SurvivalModelResult(
        tier_id=tier_id,
        tier_name=tier_name,
        population=population,
        n_patients=len(t),
        n_events=int(e.sum()),
        c_index_mean=round(float(np.mean(fold_cs)), 4),
        c_index_sd=round(float(np.std(fold_cs)), 4),
        c_index_pooled_oof=round(pooled_c, 4),
        c_index_pooled_ci95=(round(ci_lo, 4), round(ci_hi, 4)),
        notes=notes,
    )
    return res, oof_risk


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
) -> SurvivalModelResult:
    """Strict nested late fusion: inside each outer training fold, generate inner-CV risk scores
    for each modality branch, fit a meta-Cox combiner on those inner OOF risks, and predict on outer test fold.
    """
    n_folds = int(folds.max()) + 1
    oof_meta = np.zeros(len(t), dtype=np.float64)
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
        c_f = concordance_index(t[te], r_te, e[te])
        if np.isfinite(c_f):
            fold_cs.append(c_f)

    pooled_c = concordance_index(t, oof_meta, e)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t[idx], oof_meta[idx], e[idx]), len(t), n_boot=500, seed=seed)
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
        notes=notes,
    )


def _cv_l4_cross_attention(
    X_clin: np.ndarray,
    X_vis: np.ndarray,
    X_gene: np.ndarray,
    X_path: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    folds: np.ndarray,
    seed: int = 42,
) -> tuple[SurvivalModelResult, dict[str, float]]:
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

    pooled_c = concordance_index(t, oof_full, e)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t[idx], oof_full[idx], e[idx]), len(t), n_boot=500, seed=seed)
    res = SurvivalModelResult(
        tier_id="L4_wsi",
        tier_name="Structural Fusion (Genomic-Guided Cross-Attention + InfoNCE)",
        population="TCGA-LUAD Matched WSI+Omics+Clinical",
        n_patients=len(t),
        n_events=int(e.sum()),
        c_index_mean=round(float(np.mean(fold_cs)), 4),
        c_index_sd=round(float(np.std(fold_cs)), 4),
        c_index_pooled_oof=round(pooled_c, 4),
        c_index_pooled_ci95=(round(ci_lo, 4), round(ci_hi, 4)),
        notes="Trained with Cox partial likelihood inside each CV fold; small N=47 makes deep cross-attention prone to overfitting.",
    )
    dropout_audit = {
        "full_modalities_pooled_c": round(pooled_c, 4),
        "missing_wsi_pooled_c": round(concordance_index(t, oof_no_vis, e), 4),
        "missing_omics_pooled_c": round(concordance_index(t, oof_no_gen, e), 4),
    }
    return res, dropout_audit


def _cross_cohort_eval(
    X_raw: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    pen = _select_cox_penalty(X_raw[train_mask], t[train_mask], e[train_mask], seed=seed)
    imp = FoldImputerScaler().fit(X_raw[train_mask])
    mdl = CoxRidge(penalty=pen).fit(imp.transform(X_raw[train_mask]), t[train_mask], e[train_mask])
    pred_te = mdl.predict_risk(imp.transform(X_raw[test_mask]))
    t_te, e_te = t[test_mask], e[test_mask]
    c_val = concordance_index(t_te, pred_te, e_te)
    ci_lo, ci_hi = bootstrap_ci(lambda idx: concordance_index(t_te[idx], pred_te[idx], e_te[idx]), len(t_te), n_boot=500, seed=seed)
    return {
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "events_test": int(e_te.sum()),
        "selected_penalty": pen,
        "c_index": round(c_val, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def run_full_phase2_benchmark(seed: int = 42) -> dict[str, Any]:
    """Run the complete, audited Phase 2 scientific evaluation across real cohorts and simulator RL."""
    df = build_harmonized_real_cohorts(write=True)
    miss_df = missingness_report(df)
    ep_df = treatment_episodes(df)

    # 1. Survival Benchmarks on Profiled LUAD Cohort (Clinical + Omics)
    prof_mask = df["omics_profiled"].to_numpy(dtype=bool)
    df_prof = df[prof_mask].reset_index(drop=True)
    X_clin_all, clin_names = extract_raw_clinical_matrix(df_prof)
    X_gene_all, X_path_all, _ = extract_omics_feature_matrix(df_prof)
    X_omics_all = np.hstack([X_gene_all, X_path_all])
    t_all = df_prof["os_time_days"].to_numpy(dtype=np.float64)
    e_all = df_prof["os_event"].to_numpy(dtype=np.int64)
    folds_all = patient_folds(df_prof, k=5, seed=seed)

    l0_all, _ = _cv_cox_benchmark(
        X_clin_all, t_all, e_all, folds_all,
        "L0_all", "L0 — Clinical Tabular (CoxRidge)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Observed age, sex, stage, pack-years + missingness flags; fold-internal imputation.",
    )
    l2_all, _ = _cv_cox_benchmark(
        X_omics_all, t_all, e_all, folds_all,
        "L2_all", "L2 — Omics Genes + Pathways (CoxRidge)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="20 LUAD driver genes + 8 Reactome pathway fractions from cBioPortal.",
    )
    l3_all = _cv_late_fusion_cox(
        [X_clin_all, X_omics_all], t_all, e_all, folds_all,
        "L3_all", "L3 — Clinical + Omics Late Fusion (Nested Cox)", "TCGA-LUAD + CPTAC-LUAD (Profiled)",
        seed=seed, notes="Inner-CV OOF risk stacking across clinical and omics branches.",
    )

    # Per-cohort breakdown (TCGA-LUAD vs CPTAC-LUAD)
    per_cohort_results = []
    for coh_name in ("TCGA-LUAD", "CPTAC-LUAD"):
        sub = df_prof[df_prof["cohort"] == coh_name].reset_index(drop=True)
        Xc, _ = extract_raw_clinical_matrix(sub)
        Xg, Xp, _ = extract_omics_feature_matrix(sub)
        Xo = np.hstack([Xg, Xp])
        tc, ec = sub["os_time_days"].to_numpy(float), sub["os_event"].to_numpy(int)
        fc = patient_folds(sub, k=5, seed=seed)
        r0, _ = _cv_cox_benchmark(Xc, tc, ec, fc, f"L0_{coh_name}", f"L0 — Clinical ({coh_name})", coh_name, seed=seed)
        r2, _ = _cv_cox_benchmark(Xo, tc, ec, fc, f"L2_{coh_name}", f"L2 — Omics ({coh_name})", coh_name, seed=seed)
        r3 = _cv_late_fusion_cox([Xc, Xo], tc, ec, fc, f"L3_{coh_name}", f"L3 — Clinical+Omics ({coh_name})", coh_name, seed=seed)
        per_cohort_results.extend([r0, r2, r3])

    # External Cross-Cohort Generalization
    is_tcga = (df_prof["cohort"] == "TCGA-LUAD").to_numpy()
    is_cptac = (df_prof["cohort"] == "CPTAC-LUAD").to_numpy()
    X_clin_omics = np.hstack([X_clin_all, X_omics_all])
    cross_cohort = {
        "tcga_to_cptac_clinical": _cross_cohort_eval(X_clin_all, t_all, e_all, is_tcga, is_cptac, seed=seed),
        "tcga_to_cptac_omics": _cross_cohort_eval(X_omics_all, t_all, e_all, is_tcga, is_cptac, seed=seed),
        "tcga_to_cptac_combined": _cross_cohort_eval(X_clin_omics, t_all, e_all, is_tcga, is_cptac, seed=seed),
        "cptac_to_tcga_clinical": _cross_cohort_eval(X_clin_all, t_all, e_all, is_cptac, is_tcga, seed=seed),
        "cptac_to_tcga_combined": _cross_cohort_eval(X_clin_omics, t_all, e_all, is_cptac, is_tcga, seed=seed),
    }

    # 2. Matched Real-WSI + Omics + Clinical Sub-Cohort (TCGA-LUAD with downloaded full-res tiles)
    wsi_mask = (df_prof["has_wsi_features"] == 1).to_numpy()
    df_wsi = df_prof[wsi_mask].reset_index(drop=True)
    Xc_w, _ = extract_raw_clinical_matrix(df_wsi)
    Xv_w = extract_raw_wsi_matrix(df_wsi)
    # Non-graph nuclear morphology (first 9 cols) vs full morphology + Delaunay spatial graph (all 13 cols)
    morph_cols_idx = [i for i, c in enumerate(PATHOLOGY_FEATURES) if c not in ("mean_degree", "edge_len_rel_mean", "large_small_round_contact", "same_class_edge_frac")]
    Xv_morph_only = Xv_w[:, morph_cols_idx]
    Xg_w, Xp_w, _ = extract_omics_feature_matrix(df_wsi)
    Xo_w = np.hstack([Xg_w, Xp_w])
    t_w, e_w = df_wsi["os_time_days"].to_numpy(float), df_wsi["os_event"].to_numpy(int)
    folds_w = patient_folds(df_wsi, k=5, seed=seed)

    l0_w, _ = _cv_cox_benchmark(Xc_w, t_w, e_w, folds_w, "L0_wsi_sub", "L0 — Clinical Only (Matched WSI Subset)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l1a_w, _ = _cv_cox_benchmark(Xv_morph_only, t_w, e_w, folds_w, "L1a_wsi_morph", "L1a — Real WSI Nuclear Morphology (No Graph)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l1b_w, _ = _cv_cox_benchmark(Xv_w, t_w, e_w, folds_w, "L1b_wsi_graph", "L1b — Real WSI Morphology + Delaunay Spatial Graph", "TCGA-LUAD Real WSI Subset", seed=seed)
    l2_w, _ = _cv_cox_benchmark(Xo_w, t_w, e_w, folds_w, "L2_wsi_sub", "L2 — Omics Genes + Pathways (Matched WSI Subset)", "TCGA-LUAD Real WSI Subset", seed=seed)
    l3_w = _cv_late_fusion_cox([Xc_w, Xv_w, Xo_w], t_w, e_w, folds_w, "L3_wsi", "L3 — Clinical + WSI Graph + Omics Late Fusion", "TCGA-LUAD Real WSI Subset", seed=seed)
    l4_w, l4_dropout = _cv_l4_cross_attention(Xc_w, Xv_w, Xg_w, Xp_w, t_w, e_w, folds_w, seed=seed)

    # 3. Mechanistic Identifiability & Prior-Predictive Counterfactuals (L5)
    sample_row = df_prof.iloc[0].to_dict()
    p_prior = heuristic_patient_params(sample_row, v0=40.0)
    ident_diag = local_identifiability(v0=40.0, p=p_prior)
    cf_branches = run_counterfactual_laboratory(v0=40.0, center=p_prior, horizon_days=360, n_monte_carlo=50, seed=seed)

    # 4. Simulator-Trained Offline CQL + FQE Audit (L6 — explicitly SIMULATOR_TRAINED)
    ds_obs = build_simulator_dataset(n_patients=120, variant="observable", seed=seed)
    ds_orc = build_simulator_dataset(n_patients=120, variant="oracle", seed=seed)
    ag_obs = CQLAgent("observable", alpha_cql=1.0).fit(ds_obs, steps=3500, seed=seed)
    ag_orc = CQLAgent("oracle", alpha_cql=1.0).fit(ds_orc, steps=3500, seed=seed)

    fqe_obs = fitted_q_evaluation(ds_obs, ag_obs, steps=3500, seed=seed + 1)
    fqe_orc = fitted_q_evaluation(ds_orc, ag_orc, steps=3500, seed=seed + 1)

    eval_out = evaluate_policies({"observable": ag_obs, "oracle": ag_orc}, n_patients=80, seed=seed + 100)
    policy_summary = {}
    for pname, pdata in eval_out["results"].items():
        policy_summary[pname] = {
            "origin": "SIMULATED_MECHANISTIC" if pname in ("MTD", "AT50") else "SIMULATOR_TRAINED",
            "mean_undiscounted_return": round(float(np.mean(pdata["returns"])), 2),
            "mean_restricted_ttp_days": round(float(np.mean(pdata["ttp"])), 1),
            "progression_rate": round(float(np.mean(pdata["progressed"])), 3),
        }

    # Check FQE calibration error on held-out simulated patients
    def _fqe_check(agent: CQLAgent, fqe_q: torch.nn.Module, variant: str) -> dict[str, float]:
        fqe_vals, mc_vals = [], []
        for p in eval_out["params"][:40]:
            ep = rollout(40.0, p, agent.chooser(), variant)
            s0 = torch.tensor(ep.states[0])[None]
            a0 = agent.act(ep.states[0])
            with torch.no_grad():
                fqe_vals.append(float(fqe_q(s0)[0, a0].item()))
            mc_vals.append(discounted(ep.rewards, agent.gamma))
        return {
            "fqe_mean_predicted_v0": round(float(np.mean(fqe_vals)), 3),
            "true_mc_mean_discounted_return": round(float(np.mean(mc_vals)), 3),
            "fqe_mae": round(float(np.mean(np.abs(np.array(fqe_vals) - np.array(mc_vals)))), 3),
        }

    fqe_audit = {
        "observable_cql": _fqe_check(ag_obs, fqe_obs, "observable"),
        "oracle_cql": _fqe_check(ag_orc, fqe_orc, "oracle"),
    }

    # Simulator Killer Experiment: Patient A (V0=40, R0=5%) vs Patient B (V0=40, R0=35%)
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

    # 5. Conformal Calibration Stress-Test (Synthetic Drift Demonstration — NOT Real Oncology Coverage)
    rng_c = np.random.default_rng(seed)
    y_cal = rng_c.normal(0.0, 1.0, size=200)
    y_exch = rng_c.normal(0.0, 1.0, size=200)
    y_shift = rng_c.normal(0.8, 1.2, size=200)  # distribution drift
    cqr_unw = WeightedSplitConformal(alpha=0.10, lambda_temp=0.0).fit(y_cal, np.full(200, -1.0), np.full(200, 1.0))
    cov_exch, w_exch = cqr_unw.coverage(y_exch, np.full(200, -1.0), np.full(200, 1.0))
    cov_shift, w_shift = cqr_unw.coverage(y_shift, np.full(200, -1.0), np.full(200, 1.0))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment_id": "EXP-ATHENA-PHASE2-REMEDIATED",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": load_raw_manifest_sha256(),
        "cohort_summary": {
            "total_patients": len(df),
            "profiled_omics_patients": len(df_prof),
            "real_wsi_matched_patients": len(df_wsi),
            "cohorts": df["cohort"].value_counts().to_dict(),
            "missingness": miss_df.to_dict(orient="records"),
            "gdc_treatment_episodes_count": len(ep_df),
            "gdc_treatment_episodes_note": "GDC treatment logs contain agent/start/end metadata without per-cycle tumour burden; unsuitable for offline RL.",
        },
        "survival_benchmarks_full_luad": [m.model_dump() for m in [l0_all, l2_all, l3_all]],
        "survival_benchmarks_per_cohort": [m.model_dump() for m in per_cohort_results],
        "external_cross_cohort_generalization": cross_cohort,
        "survival_benchmarks_matched_real_wsi": {
            "tiers": [m.model_dump() for m in [l0_w, l1a_w, l1b_w, l2_w, l3_w, l4_w]],
            "l4_modality_dropout_ablation": l4_dropout,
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
    return report
