"""ATHENA Phase 6.0-6.2 & 6.5 Tests: Target-Trial Emulation, Longitudinal MSM & Causal Interface."""

from __future__ import annotations

import pytest

from athena_api.main import (
    get_causal_target_trial_diagnostics,
    serve_observatory_ui,
)
from athena_causal.diagnostics import audit_real_gdc_observational_causality
from athena_causal.estimands import (
    TargetTrialValidationError,
    build_default_luad_target_trial,
    validate_target_trial_specification,
)
from athena_causal.marginal_structural import (
    fit_longitudinal_msm,
    generate_known_ground_truth_longitudinal_msm,
)
from athena_causal.target_trial import (
    generate_known_ground_truth_trial,
    run_target_trial_emulation,
)
from athena_contracts import CausalEstimandType, ProvenanceOrigin


def test_p6_0_target_trial_validation_blocks_incomplete_or_consumed_splits() -> None:
    """P6.0: Missing identification fields or consumed splits fail pre-execution validation."""
    valid = build_default_luad_target_trial()
    res = validate_target_trial_specification(valid)
    assert res["valid"] is True
    assert len(res["config_sha256"]) == 64

    # Missing confounders fails
    bad_conf = valid.model_copy(update={"baseline_confounders": []})
    with pytest.raises(TargetTrialValidationError):
        validate_target_trial_specification(bad_conf)

    # Consumed split blocked
    bad_ds = valid.model_copy(update={"dataset_id": "ONCOSG-LUAD"})
    with pytest.raises(TargetTrialValidationError):
        validate_target_trial_specification(bad_ds)

    # Unchecked patient overlap blocked
    bad_ov = valid.model_copy(update={"patient_overlap_checked": False})
    with pytest.raises(TargetTrialValidationError):
        validate_target_trial_specification(bad_ov)


def test_p6_1_target_trial_estimators_and_bias_positivity_refusals() -> None:
    """P6.1: AIPW/TMLE/IPTW/OW recover known ground-truth ATE while immortal-time/positivity/prevalent-user probes refuse."""
    spec = build_default_luad_target_trial(
        dataset_id="SYNTHETIC-GROUND-TRUTH-BENCHMARK",
        estimand_type=CausalEstimandType.ATE,
        design_type="SIMULATED_BENCHMARK",
    )
    df, exact_ate = generate_known_ground_truth_trial(n_patients=1000, true_ate=0.18, seed=6100)

    aipw = run_target_trial_emulation(spec, df, estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC, n_boot=80)
    tmle = run_target_trial_emulation(spec, df, estimator="TMLE", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC, n_boot=80)
    assert aipw.status == "ESTIMATED_QUALIFIED"
    assert tmle.status == "ESTIMATED_QUALIFIED"
    assert aipw.estimate is not None and abs(aipw.estimate - exact_ate) <= 0.06
    assert tmle.estimate is not None and abs(tmle.estimate - exact_ate) <= 0.06
    assert aipw.max_abs_smd is not None and aipw.max_abs_smd < 0.15
    assert aipw.e_value_point is not None and aipw.e_value_point > 1.0
    assert aipw.negative_control_passed is True
    assert "primary_cif_diff" in aipw.competing_risk_cif

    # Immortal-time bias MUST refuse
    df_itb, _ = generate_known_ground_truth_trial(n_patients=400, inject_immortal_time=True, seed=6110)
    itb = run_target_trial_emulation(spec, df_itb, estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC)
    assert itb.status == "REFUSED_IDENTIFICATION_FAILURE"
    assert "IMMORTAL_TIME_BIAS" in itb.bias_flags

    # Positivity violation MUST refuse
    df_pos, _ = generate_known_ground_truth_trial(n_patients=400, inject_positivity_violation=True, seed=6111)
    pos = run_target_trial_emulation(spec, df_pos, estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC)
    assert pos.status == "REFUSED_IDENTIFICATION_FAILURE"
    assert "POSITIVITY_VIOLATION" in pos.bias_flags

    # Prevalent-user design MUST refuse
    prev_spec = spec.model_copy(update={"design_type": "PREVALENT_USER"})
    prev = run_target_trial_emulation(prev_spec, df.iloc[:300].copy(), estimator="AIPW", origin=ProvenanceOrigin.SIMULATED_MECHANISTIC)
    assert prev.status == "REFUSED_IDENTIFICATION_FAILURE"
    assert "PREVALENT_USER_BIAS" in prev.bias_flags

    # Real GDC observational audit honestly refuses unsupported estimation
    gdc = audit_real_gdc_observational_causality()
    assert gdc["target_trial_report"]["status"] != "ESTIMATED_QUALIFIED"


def test_p6_2_longitudinal_msm_recovers_time_varying_confounding() -> None:
    """P6.2: Stabilized longitudinal MSM beats naive regression on Robins treatment-confounder feedback DGP."""
    timelines, outcomes, exact_slope = generate_known_ground_truth_longitudinal_msm(
        n_patients=1000, n_intervals=4, true_cumulative_effect_per_dose=0.40, seed=6201
    )
    res = fit_longitudinal_msm(timelines, outcomes)
    msm_err = abs(res["msm_slope_per_dose"] - exact_slope)
    naive_err = abs(res["naive_conditioned_slope_per_dose"] - exact_slope)
    assert msm_err <= 0.08
    assert msm_err < naive_err
    assert len(res["interval_diagnostics"]) == 4
    assert set(res["weight_truncation_sensitivity"].keys()) == {"q95", "q99", "q100"}


def test_p6_5_causal_api_and_xss_safe_workbench() -> None:
    """P6.5: Causal API enforces capability gate & Phase 6 UI renders XSS-safe SVG/Canvas charts with zero innerHTML."""
    out = get_causal_target_trial_diagnostics()
    assert out["capability_gate_verified"] == "CAUSAL_ESTIMATION_RESEARCH_READY"
    assert out["causal_validated_gate_status"] == "PARTIAL_REFUSAL_ONLY"
    assert "RESEARCH USE ONLY" in out["research_only_warning"]

    rep = out["target_trial_report"]
    assert "ATT_AIPW" in rep["estimators"]
    assert "RISK_RATIO_AIPW" in rep["estimators"]
    assert "logistic_regression" in rep["transparent_baselines"]
    assert "cox_proportional_hazards" in rep["transparent_baselines"]
    assert rep["transparent_baselines"]["propensity_1to1_matching"]["n_matched_pairs"] > 100
    assert rep["sensitivity_diagnostics"]["negative_control_exposure"]["passed"] is True
    assert len(rep["sensitivity_diagnostics"]["tipping_point_curve"]) >= 1

    msm_rep = out["longitudinal_msm_report"]
    assert msm_rep["competing_risk_irregular_benchmark"]["irregularity_detected"] is True
    assert msm_rep["competing_risk_irregular_benchmark"]["competing_events_count"] > 0

    html = serve_observatory_ui().body.decode("utf-8")
    p6_start = html.index("async function initPhase6Workbench()")
    assert "innerHTML" not in html[p6_start:]
    for elem_id in ("p6DagSvg", "p6OverlapCanvas", "p6LoveCanvas", "p6GammaCanvas", "p6SupportCanvas"):
        assert elem_id in html
    assert "Phase 6 Causal Inference &amp; Policy Research Workbench" in html
    assert "NO TREATMENT EXECUTION" in html
