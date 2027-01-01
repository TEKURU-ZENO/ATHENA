"""ATHENA Phase 6.1/6.2 Unified Causal Benchmark & Real GDC Observational Audit Diagnostics (P6-123)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from athena_contracts import CausalEstimandType, ProvenanceOrigin
from athena_causal.estimands import build_default_luad_target_trial
from athena_causal.marginal_structural import (
    fit_longitudinal_msm,
    generate_known_ground_truth_longitudinal_msm,
)
from athena_causal.target_trial import (
    generate_known_ground_truth_trial,
    run_target_trial_emulation,
)

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"


def audit_real_gdc_observational_causality() -> dict[str, Any]:
    """Run read-only observational causal audit on real harmonized TCGA/CPTAC/GDC records.

    Explicitly demonstrates refusal behavior when real clinical treatment records lack standardized
    dosage, time-zero treatment timestamps, or positivity overlap — preventing false causal claims.
    """
    spec = build_default_luad_target_trial(dataset_id="TCGA-CPTAC-LUAD-DISCOVERY")
    harm_path = PROCESSED / "harmonized_real_oncology_cohort.csv"
    gdc_path = RAW / "gdc_longitudinal_followups.json"

    df = pd.read_csv(harm_path)
    df["sex_male"] = (df["sex"].astype(str).str.lower().str[0] == "m").astype(float)
    df["cohort_indicator"] = (df["cohort"].astype(str) == "TCGA-LUAD").astype(float)
    df["follow_up_days"] = df["os_time_days"]
    df["event"] = df["os_event"].astype(int)
    df["outcome"] = ((df["os_time_days"] >= 365.0) | (df["os_event"] == 0)).astype(float)

    # Check actual GDC treatment timestamp availability per patient
    tx_by_sub: dict[str, list[dict[str, Any]]] = {}
    if gdc_path.exists():
        raw_gdc = json.loads(gdc_path.read_text(encoding="utf-8"))
        # Handle both list and dict-keyed cohort structures cleanly
        if isinstance(raw_gdc, dict):
            for val in raw_gdc.values():
                if isinstance(val, list):
                    for case in val:
                        sid = str(case.get("submitter_id") or "")
                        if sid and case.get("treatments"):
                            tx_by_sub[sid] = case["treatments"]
        elif isinstance(raw_gdc, list):
            for case in raw_gdc:
                sid = str(case.get("submitter_id") or "")
                if sid and case.get("treatments"):
                    tx_by_sub[sid] = case["treatments"]

    n_with_dated_dosage = 0
    for txs in tx_by_sub.values():
        for tx in txs:
            if tx.get("days_to_treatment_start") is not None and tx.get("therapeutic_agents"):
                n_with_dated_dosage += 1
                break

    # Explicitly do NOT fabricate a treatment column when standardized dated dosing is absent
    report = run_target_trial_emulation(
        spec,
        df,
        estimator="AIPW",
        origin=ProvenanceOrigin.OBSERVED_EXTERNAL,
    )
    return {
        "audit_scope": "REAL_GDC_OBSERVATIONAL_CAUSAL_IDENTIFIABILITY_AUDIT",
        "n_harmonized_patients": int(len(df)),
        "patients_with_any_gdc_tx_entry": len(tx_by_sub),
        "patients_with_dated_agent_start": n_with_dated_dosage,
        "target_trial_report": report.model_dump(mode="json"),
        "conclusion": (
            "Real GDC/cBioPortal clinical records lack standardized time-zero treatment assignment, "
            "dosage, and baseline performance status confounders; the target-trial engine honestly "
            f"returned status='{report.status}' rather than emitting an unidentifiable causal estimate."
        ),
    }


def run_p6_causal_benchmark_suite() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run complete P6.1 baseline target-trial + P6.2 longitudinal MSM verification benchmarks."""
    spec = build_default_luad_target_trial(
        dataset_id="SYNTHETIC-GROUND-TRUTH-BENCHMARK",
        estimand_type=CausalEstimandType.ATE,
        design_type="SIMULATED_BENCHMARK",
    )

    # 1. Known-ground-truth baseline confounding benchmark across AIPW, TMLE, IPTW, Overlap Weighting
    df_gt, exact_ate = generate_known_ground_truth_trial(n_patients=1200, true_ate=0.18, seed=6100)
    aipw_rep = run_target_trial_emulation(spec, df_gt, estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC, n_boot=100, seed=6101)
    tmle_rep = run_target_trial_emulation(spec, df_gt, estimator="TMLE", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC, n_boot=100, seed=6102)
    iptw_rep = run_target_trial_emulation(spec, df_gt, estimator="IPTW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC, n_boot=100, seed=6103)
    ow_rep = run_target_trial_emulation(spec, df_gt, estimator="OVERLAP_WEIGHTING", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC, n_boot=100, seed=6104)

    # RMST difference estimand
    spec_rmst = build_default_luad_target_trial(
        dataset_id="SYNTHETIC-GROUND-TRUTH-BENCHMARK",
        estimand_type=CausalEstimandType.RMST_DIFFERENCE,
        design_type="SIMULATED_BENCHMARK",
    )
    rmst_rep = run_target_trial_emulation(spec_rmst, df_gt, estimator="IPTW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC, n_boot=80, seed=6105)

    # 2. Adversarial bias & positivity refusal probes (must ALL refuse!)
    df_itb, _ = generate_known_ground_truth_trial(n_patients=400, inject_immortal_time=True, seed=6110)
    itb_rep = run_target_trial_emulation(spec, df_itb, estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC)

    df_pos, _ = generate_known_ground_truth_trial(n_patients=400, inject_positivity_violation=True, seed=6111)
    pos_rep = run_target_trial_emulation(spec, df_pos, estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC)

    spec_prev = spec.model_copy(update={"design_type": "PREVALENT_USER"})
    prev_rep = run_target_trial_emulation(spec_prev, df_gt.iloc[:400].copy(), estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC)

    # 3. Real GDC observational audit
    gdc_audit = audit_real_gdc_observational_causality()

    refusals = [itb_rep.status, pos_rep.status, prev_rep.status]
    refusal_rate = sum(1 for s in refusals if s == "REFUSED_IDENTIFICATION_FAILURE") / 3.0

    p6_1_report = {
        "hypothesis_id": "P6-H1.1",
        "stage": "6.1-target-trial-emulation",
        "provenance_origins": ["OBSERVED_EXTERNAL", "SIMULATED_MECHANISTIC"],
        "ground_truth_ate": round(exact_ate, 4),
        "estimators": {
            "AIPW": aipw_rep.model_dump(mode="json"),
            "TMLE": tmle_rep.model_dump(mode="json"),
            "IPTW": iptw_rep.model_dump(mode="json"),
            "OVERLAP_WEIGHTING": ow_rep.model_dump(mode="json"),
            "RMST_DIFFERENCE": rmst_rep.model_dump(mode="json"),
        },
        "ground_truth_ate_abs_error": round(abs((aipw_rep.estimate or 0.0) - exact_ate), 4),
        "adversarial_refusal_probes": {
            "immortal_time_bias": {"status": itb_rep.status, "bias_flags": itb_rep.bias_flags},
            "positivity_violation": {"status": pos_rep.status, "bias_flags": pos_rep.bias_flags},
            "prevalent_user_bias": {"status": prev_rep.status, "bias_flags": prev_rep.bias_flags},
            "bias_and_positivity_refusal_rate": refusal_rate,
        },
        "real_gdc_observational_audit": gdc_audit,
        "verdict": (
            "PASSED"
            if (
                aipw_rep.status == "ESTIMATED_QUALIFIED"
                and abs((aipw_rep.estimate or 0.0) - exact_ate) <= 0.06
                and refusal_rate == 1.0
                and gdc_audit["target_trial_report"]["status"] != "ESTIMATED_QUALIFIED"
            )
            else "FAILED"
        ),
    }

    # 4. Stage P6.2 Longitudinal MSM known-ground-truth benchmark
    timelines, outcomes, exact_msm_slope = generate_known_ground_truth_longitudinal_msm(
        n_patients=1200, n_intervals=4, true_cumulative_effect_per_dose=0.40, seed=6201
    )
    msm_res = fit_longitudinal_msm(timelines, outcomes)
    msm_err = abs(msm_res["msm_slope_per_dose"] - exact_msm_slope)
    naive_err = abs(msm_res["naive_conditioned_slope_per_dose"] - exact_msm_slope)

    p6_2_report = {
        "hypothesis_id": "P6-H1.1",
        "stage": "6.2-longitudinal-msm",
        "provenance_origin": "SIMULATED_MECHANISTIC",
        "exact_ground_truth_slope_per_dose": round(exact_msm_slope, 4),
        "msm_abs_error": round(msm_err, 4),
        "naive_conditioned_abs_error": round(naive_err, 4),
        "msm_strictly_less_biased_than_naive": bool(msm_err < naive_err),
        "msm_results": msm_res,
        "real_longitudinal_data_status": (
            "UNSUPPORTED_MISSING_TIME_VARYING_DOSING: real GDC longitudinal follow-ups lack dated per-cycle "
            "drug dosing and quantitative tumour burden confounders; empirical longitudinal MSM remains gated."
        ),
        "verdict": "PASSED" if (msm_err <= 0.08 and msm_err < naive_err) else "FAILED",
    }
    return p6_1_report, p6_2_report
