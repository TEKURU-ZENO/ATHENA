"""ATHENA Phase 6.1 (P6-101..P6-109, P6-123): Target-Trial Emulation Engine & Bias Detectors."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from athena_contracts import (
    CausalAnalysisReport,
    CausalEstimandType,
    ExecutionClass,
    ProvenanceOrigin,
    TargetTrialSpecification,
)
from athena_causal.doubly_robust import (
    bootstrap_causal_ci,
    estimate_aipw,
    estimate_competing_risk_cif,
    estimate_g_computation,
    estimate_rmst_difference,
    estimate_tmle,
)
from athena_causal.estimands import validate_target_trial_specification
from athena_causal.propensity import (
    compute_covariate_balance_smd,
    compute_effective_sample_size,
    evaluate_propensity_overlap,
    fit_propensity_model,
)
from athena_causal.sensitivity import (
    compute_e_value,
    run_negative_control_check,
    run_tipping_point_analysis,
)
from athena_causal.weighting import compute_ipcw_weights, compute_iptw_weights, compute_overlap_weights


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_immortal_time_bias(df: pd.DataFrame, *, grace_period_days: float = 0.0) -> dict[str, Any]:
    """Detect immortal-time bias when treatment starts after time zero without grace-period / clone-censor handling (P6-105)."""
    if "treatment_start_day" not in df.columns or "time_zero_day" not in df.columns:
        return {"detected": False, "n_delayed_treated": 0, "reason": "No treatment_start_day column provided."}
    t0 = df["time_zero_day"].to_numpy(dtype=float)
    ts = df["treatment_start_day"].to_numpy(dtype=float)
    a = df["treatment"].to_numpy(dtype=int)
    fu = df["follow_up_days"].to_numpy(dtype=float) if "follow_up_days" in df.columns else np.full(len(df), np.inf)

    delayed = (a == 1) & np.isfinite(ts) & ((ts - t0) > grace_period_days)
    post_fu = (a == 1) & np.isfinite(ts) & (ts > fu)
    n_delayed = int(np.sum(delayed))
    n_post = int(np.sum(post_fu))
    detected = (n_delayed > 0) or (n_post > 0)
    return {
        "detected": detected,
        "n_delayed_treated": n_delayed,
        "n_treated_after_followup": n_post,
        "reason": (
            f"IMMORTAL_TIME_BIAS: {n_delayed} treated patients initiated therapy after grace period "
            f"({grace_period_days}d) and {n_post} after follow-up end; naive baseline classification is biased."
            if detected
            else "Time-zero treatment alignment verified within declared grace period."
        ),
    }


def detect_prevalent_user_bias(df: pd.DataFrame, spec: TargetTrialSpecification) -> dict[str, Any]:
    """Detect prevalent-user exposure predating time zero (P6-106)."""
    n_prior = 0
    if "prior_treatment_before_t0" in df.columns:
        n_prior = int(np.sum(df["prior_treatment_before_t0"].fillna(0).astype(int) > 0))
    detected = (spec.design_type == "PREVALENT_USER") or (n_prior > 0)
    return {
        "detected": detected,
        "n_prevalent_users": n_prior,
        "reason": (
            f"PREVALENT_USER_BIAS: design_type={spec.design_type}, {n_prior} patients had exposure prior to time zero."
            if detected
            else "New-user eligibility verified (0 prior exposures before time zero)."
        ),
    }


def generate_known_ground_truth_trial(
    *,
    n_patients: int = 1200,
    true_ate: float = 0.18,
    confounding_strength: float = 0.75,
    seed: int = 6100,
    inject_immortal_time: bool = False,
    inject_positivity_violation: bool = False,
) -> tuple[pd.DataFrame, float]:
    """Generate a synthetic DGP with exact known ground-truth ATE for estimator validation (P6.1)."""
    rng = np.random.default_rng(seed)
    age = rng.normal(65.0, 9.0, size=n_patients)
    stage = rng.choice([1.0, 2.0, 3.0, 4.0], size=n_patients, p=[0.30, 0.25, 0.25, 0.20])
    sex_male = rng.binomial(1, 0.50, size=n_patients).astype(float)
    cohort_ind = rng.binomial(1, 0.50, size=n_patients).astype(float)

    age_z = (age - 65.0) / 9.0
    stage_z = (stage - 2.35) / 1.1

    if inject_positivity_violation:
        # Stage 4 patients have near-100% treatment probability -> positivity collapse
        logit_p = np.where(stage >= 3.0, 7.5, -7.5)
    else:
        logit_p = confounding_strength * (0.55 * stage_z - 0.35 * age_z + 0.20 * cohort_ind)
    p_treat = 1.0 / (1.0 + np.exp(-logit_p))
    treatment = rng.binomial(1, p_treat)

    # Known linear-in-probability outcome DGP with exact ground-truth ATE = true_ate
    base_prob = 0.52 - 0.12 * stage_z - 0.06 * age_z + 0.03 * sex_male
    p_y1 = np.clip(base_prob + true_ate, 0.03, 0.97)
    p_y0 = np.clip(base_prob, 0.03, 0.97)
    exact_ate = float(np.mean(p_y1 - p_y0))
    y = rng.binomial(1, np.where(treatment == 1, p_y1, p_y0)).astype(float)

    # Survival times aligned with outcome + independent competing event & negative-control outcome
    fu_days = np.where(y > 0.5, rng.uniform(365.0, 720.0, size=n_patients), rng.uniform(30.0, 360.0, size=n_patients))
    ev = (y < 0.5).astype(int)
    comp_code = np.where(ev == 1, 1, np.where(rng.random(n_patients) < 0.05, 2, 0))
    nco = rng.normal(0.0, 1.0, size=n_patients)  # independent of treatment

    t_start = np.where(treatment == 1, rng.uniform(0.0, 10.0, size=n_patients), np.nan)
    if inject_immortal_time:
        t_start = np.where(treatment == 1, rng.uniform(60.0, 180.0, size=n_patients), np.nan)

    df = pd.DataFrame(
        {
            "patient_id": [f"SYN-{i:04d}" for i in range(n_patients)],
            "age_years": age,
            "stage_numeric": stage,
            "sex_male": sex_male,
            "cohort_indicator": cohort_ind,
            "treatment": treatment,
            "outcome": y,
            "follow_up_days": fu_days,
            "event": ev,
            "competing_event_code": comp_code,
            "negative_control_outcome": nco,
            "time_zero_day": np.zeros(n_patients),
            "treatment_start_day": t_start,
            "prior_treatment_before_t0": np.zeros(n_patients, dtype=int),
        }
    )
    return df, exact_ate


def run_target_trial_emulation(
    spec: TargetTrialSpecification,
    df: pd.DataFrame,
    *,
    estimator: str = "AIPW",
    origin: ProvenanceOrigin = ProvenanceOrigin.DERIVED_FROM_OBSERVED,
    n_boot: int = 120,
    seed: int = 6101,
) -> CausalAnalysisReport:
    """Execute a pre-registered target trial with full bias, positivity, balance & sensitivity gating (P6-101..P6-123)."""
    validate_target_trial_specification(spec)

    # 1. Eligibility & missingness filtering (P6-102, P6-109)
    conf_cols = [c for c in spec.baseline_confounders if c in df.columns]
    work = df.copy()
    required_cols = ["treatment", "outcome"] + conf_cols
    missing_req = [c for c in required_cols if c not in work.columns]
    rep_id = f"CAUSAL-{spec.trial_id}-{hashlib.sha256(f'{spec.trial_id}:{estimator}:{len(work)}'.encode()).hexdigest()[:6].upper()}"

    if missing_req:
        return CausalAnalysisReport(
            report_id=rep_id,
            trial_id=spec.trial_id,
            hypothesis_id=spec.hypothesis_id,
            estimand_type=spec.estimand.estimand_type,
            estimator_name=estimator,
            status="INSUFFICIENT_DATA",
            refusal_reasons=[f"MISSING_REQUIRED_COLUMNS: {missing_req}"],
            provenance_origins=[origin],
            limitations=["Target trial refused due to missing required treatment, outcome, or confounder fields."],
            created_at_utc=_utc_now(),
        )

    elig_mask = work["treatment"].notna() & work["outcome"].notna()
    for c in conf_cols:
        elig_mask &= work[c].notna()
    if "follow_up_days" in work.columns:
        elig_mask &= work["follow_up_days"].notna() & (work["follow_up_days"] > 0)
    elig = work.loc[elig_mask].reset_index(drop=True)

    n_elig = len(elig)
    a = elig["treatment"].to_numpy(dtype=int)
    n_t = int(np.sum(a == 1))
    n_c = int(np.sum(a == 0))

    refusal_reasons: list[str] = []
    bias_flags: list[str] = []

    if n_elig < 30 or n_t < 10 or n_c < 10:
        refusal_reasons.append(f"INSUFFICIENT_ARM_COUNTS: n_eligible={n_elig}, n_treated={n_t}, n_comparator={n_c}.")
        return CausalAnalysisReport(
            report_id=rep_id,
            trial_id=spec.trial_id,
            hypothesis_id=spec.hypothesis_id,
            estimand_type=spec.estimand.estimand_type,
            estimator_name=estimator,
            status="INSUFFICIENT_DATA",
            refusal_reasons=refusal_reasons,
            n_eligible=n_elig,
            n_treated=n_t,
            n_comparator=n_c,
            provenance_origins=[origin],
            limitations=["Insufficient patients in one or both treatment arms for causal identification."],
            created_at_utc=_utc_now(),
        )

    # 2. Immortal-time & prevalent-user bias detection (P6-105, P6-106)
    itb = detect_immortal_time_bias(elig, grace_period_days=spec.grace_period_days)
    if itb["detected"]:
        bias_flags.append("IMMORTAL_TIME_BIAS")
        refusal_reasons.append(itb["reason"])

    pub = detect_prevalent_user_bias(elig, spec)
    if pub["detected"]:
        bias_flags.append("PREVALENT_USER_BIAS")
        refusal_reasons.append(pub["reason"])

    # 3. Propensity, overlap, weighting, covariate balance & ESS (P6-110..P6-118)
    X = elig[conf_cols].to_numpy(dtype=float)
    y = elig["outcome"].to_numpy(dtype=float)
    ps_out = fit_propensity_model(X, a)
    ps = ps_out["propensity"]
    overlap = evaluate_propensity_overlap(ps, a)

    est_type = spec.estimand.estimand_type.value
    if estimator.upper() == "OVERLAP_WEIGHTING":
        w = compute_overlap_weights(a, ps)
    else:
        w = compute_iptw_weights(a, ps, estimand=est_type, stabilized=True)

    smd_map = compute_covariate_balance_smd(X, a, conf_cols, weights=w)
    finite_smds = [abs(v) for v in smd_map.values() if np.isfinite(v)]
    max_smd = round(max(finite_smds), 4) if finite_smds else None
    ess_t = round(compute_effective_sample_size(w[a == 1]), 2)
    ess_c = round(compute_effective_sample_size(w[a == 0]), 2)

    if not overlap["positivity_ok"]:
        bias_flags.append("POSITIVITY_VIOLATION")
        refusal_reasons.append(
            f"POSITIVITY_VIOLATION: violation_rate={overlap['violation_rate']} ({overlap['positivity_violations_count']} pts outside common support)."
        )
    if max_smd is not None and max_smd > 0.25:
        bias_flags.append("SEVERE_COVARIATE_IMBALANCE")
        refusal_reasons.append(f"COVARIATE_IMBALANCE: weighted max|SMD|={max_smd} exceeds 0.25 safety limit.")
    if ess_t < 15.0 or ess_c < 15.0:
        bias_flags.append("LOW_EFFECTIVE_SAMPLE_SIZE")
        refusal_reasons.append(f"LOW_ESS: weighted ESS treated={ess_t}, comparator={ess_c} (< 15).")

    if refusal_reasons:
        return CausalAnalysisReport(
            report_id=rep_id,
            trial_id=spec.trial_id,
            hypothesis_id=spec.hypothesis_id,
            estimand_type=spec.estimand.estimand_type,
            estimator_name=estimator,
            status="REFUSED_IDENTIFICATION_FAILURE",
            refusal_reasons=refusal_reasons,
            bias_flags=bias_flags,
            n_eligible=n_elig,
            n_treated=n_t,
            n_comparator=n_c,
            covariate_balance_smd=smd_map,
            max_abs_smd=max_smd,
            ess_treated=ess_t,
            ess_comparator=ess_c,
            positivity_violations_count=overlap["positivity_violations_count"],
            overlap_summary=overlap,
            provenance_origins=[origin],
            limitations=list(spec.estimand.prohibited_interpretations),
            created_at_utc=_utc_now(),
        )

    # 4. Compute requested causal estimator + patient-level bootstrap 95% CI (P6-114..P6-119)
    ipcw = None
    if "follow_up_days" in elig.columns and "event" in elig.columns:
        ipcw = compute_ipcw_weights(
            elig["follow_up_days"].to_numpy(dtype=float),
            elig["event"].to_numpy(dtype=int),
            horizon=spec.estimand.horizon_days,
        )

    est_upper = estimator.upper()

    def _fit_on_idx(idx: np.ndarray) -> float:
        Xi, ai, yi = X[idx], a[idx], y[idx]
        if ai.sum() < 5 or (1 - ai).sum() < 5:
            return float("nan")
        psi = fit_propensity_model(Xi, ai)["propensity"]
        if spec.estimand.estimand_type == CausalEstimandType.RMST_DIFFERENCE and "follow_up_days" in elig.columns:
            wi = compute_iptw_weights(ai, psi, estimand="ATE", stabilized=True)
            return estimate_rmst_difference(
                elig["follow_up_days"].to_numpy(dtype=float)[idx],
                elig["event"].to_numpy(dtype=int)[idx],
                ai,
                wi,
                horizon=spec.estimand.horizon_days,
            )["rmst_diff_days"]
        if est_upper == "TMLE":
            return estimate_tmle(Xi, ai, yi, psi)["estimate"]
        if est_upper == "G_COMPUTATION":
            return estimate_g_computation(Xi, ai, yi, estimand=est_type)
        if est_upper == "IPTW":
            wi = compute_iptw_weights(ai, psi, estimand=est_type, stabilized=True)
            return float(np.sum(wi[ai == 1] * yi[ai == 1]) / np.sum(wi[ai == 1]) - np.sum(wi[ai == 0] * yi[ai == 0]) / np.sum(wi[ai == 0]))
        if est_upper == "OVERLAP_WEIGHTING":
            wi = compute_overlap_weights(ai, psi)
            return float(np.sum(wi[ai == 1] * yi[ai == 1]) / np.sum(wi[ai == 1]) - np.sum(wi[ai == 0] * yi[ai == 0]) / np.sum(wi[ai == 0]))
        return estimate_aipw(Xi, ai, yi, psi, estimand=est_type)["estimate"]

    point_est = float(_fit_on_idx(np.arange(n_elig)))
    boot = bootstrap_causal_ci(_fit_on_idx, n_elig, n_boot=n_boot, seed=seed)

    # 5. Sensitivity analysis (Gamma* tipping point, E-value, negative control, competing risk) (P6-120..P6-122)
    sens = run_tipping_point_analysis(y, a, ps, n_boot=min(n_boot, 100), seed=seed + 1)
    mu1 = float(np.sum(w[a == 1] * y[a == 1]) / max(np.sum(w[a == 1]), 1e-9))
    mu0 = float(np.sum(w[a == 0] * y[a == 0]) / max(np.sum(w[a == 0]), 1e-9))
    rr_approx = float(np.clip(mu1, 0.01, 0.99) / np.clip(mu0, 0.01, 0.99))
    eval_dict = compute_e_value(rr_approx)

    nco_passed: bool | None = None
    if "negative_control_outcome" in elig.columns:
        nco_res = run_negative_control_check(
            a, elig["negative_control_outcome"].to_numpy(dtype=float), w, n_boot=min(n_boot, 100), seed=seed + 2
        )
        nco_passed = bool(nco_res["passed"])

    cif_dict: dict[str, float] = {}
    if "competing_event_code" in elig.columns and "follow_up_days" in elig.columns:
        cif_dict = estimate_competing_risk_cif(
            elig["follow_up_days"].to_numpy(dtype=float),
            elig["competing_event_code"].to_numpy(dtype=int),
            a,
            horizon=spec.estimand.horizon_days,
        )

    return CausalAnalysisReport(
        report_id=rep_id,
        trial_id=spec.trial_id,
        hypothesis_id=spec.hypothesis_id,
        estimand_type=spec.estimand.estimand_type,
        estimator_name=estimator,
        status="ESTIMATED_QUALIFIED",
        refusal_reasons=[],
        bias_flags=bias_flags,
        n_eligible=n_elig,
        n_treated=n_t,
        n_comparator=n_c,
        estimate=round(point_est, 4),
        ci_low=round(boot["ci_low"], 4),
        ci_high=round(boot["ci_high"], 4),
        se=round(boot["se"], 4),
        p_value=round(boot["p_value"], 4),
        covariate_balance_smd=smd_map,
        max_abs_smd=max_smd,
        ess_treated=ess_t,
        ess_comparator=ess_c,
        positivity_violations_count=overlap["positivity_violations_count"],
        overlap_summary=overlap,
        sensitivity_gamma_star=sens.get("gamma_star"),
        e_value_point=eval_dict["e_value_point"],
        e_value_ci=eval_dict["e_value_ci"],
        negative_control_passed=nco_passed,
        competing_risk_cif=cif_dict,
        provenance_origins=[origin],
        limitations=list(spec.estimand.prohibited_interpretations)
        + ["Conditional on declared identification assumptions; unmeasured confounding cannot be ruled out empirically."],
        created_at_utc=_utc_now(),
    )
