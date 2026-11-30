"""Integration Tests for Phase 2 ATHENA FastAPI Gateway Endpoints."""

from __future__ import annotations

from athena_api.main import (
    CounterfactualRequest,
    PolicyRecommendRequest,
    SimulationRequest,
    get_experiment_registry,
    get_patient_features,
    get_patient_state,
    health_check,
    list_cohorts,
    list_patients,
    recommend_simulator_policy,
    run_counterfactuals,
    run_simulation,
    serve_observatory_ui,
)


def test_api_health_cohorts_and_patient_missingness() -> None:
    h = health_check()
    assert h["status"] == "healthy"
    assert h["total_luad_patients"] >= 450
    assert h["real_wsi_matched_patients"] >= 40

    coh = list_cohorts()
    assert set(coh["cohorts"].keys()) == {"TCGA-LUAD", "CPTAC-LUAD"}

    pats = list_patients(cohort=None, wsi_only=True, limit=5)["patients"]
    assert len(pats) >= 5
    p_key = pats[0]["patient_key"]

    st = get_patient_state(p_key)
    assert st["patient_record"]["provenance"]["origin_type"] == "OBSERVED_EXTERNAL"
    assert st["simulator_prior_theta"]["origin"] == "PRIOR_HEURISTIC"

    feat = get_patient_features(p_key)
    assert feat["wsi_spatial_graph"] is not None
    assert feat["wsi_spatial_graph"]["origin"] == "DERIVED_FROM_OBSERVED"

    sim = run_simulation(SimulationRequest(patient_key=p_key, horizon_days=180, policy_type="AT50"))
    assert sim["origin"] == "SIMULATED_MECHANISTIC"
    assert len(sim["trajectory"]) >= 10

    cf = run_counterfactuals(CounterfactualRequest(patient_key=p_key, horizon_days=180, n_monte_carlo=15))
    assert cf["origin"] == "SIMULATED_MECHANISTIC"
    assert len(cf["branches"]) == 4

    pol = recommend_simulator_policy(PolicyRecommendRequest(burden_ratio=1.0, resistant_fraction=0.35))
    assert pol["origin"] == "SIMULATOR_TRAINED"

    exp = get_experiment_registry()
    assert exp["experiment_id"] == "EXP-ATHENA-PHASE2-REMEDIATED"
    assert "survival_benchmarks_full_luad" in exp

    ui = serve_observatory_ui()
    assert "PHASE 2 AUDITED" in ui.body.decode("utf-8")
