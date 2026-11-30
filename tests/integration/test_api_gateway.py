"""Integration Tests for ATHENA FastAPI Gateway Endpoints."""

from __future__ import annotations

from athena_api.main import (
    CounterfactualRequest,
    PolicyRecommendRequest,
    SimulationRequest,
    get_experiment_registry,
    get_patient_multimodal_features,
    get_patient_twin_state,
    health_check,
    list_cohorts,
    list_patients,
    recommend_cql_policy,
    run_patient_counterfactuals,
    run_patient_simulation,
    serve_observatory_ui,
)


def test_api_health_and_real_cohort_provenance() -> None:
    data = health_check()
    assert data["status"] == "healthy"
    assert data["synthetic_data"] is False
    assert data["total_real_patients_loaded"] > 200

    cohorts = list_cohorts()
    assert cohorts["synthetic_data"] is False
    assert cohorts["cohort_audit"]["leakage_detected"] is False


def test_api_patient_twin_state_and_counterfactuals() -> None:
    pat_resp = list_patients(cohort=None, split_group=None, limit=5)
    pats = pat_resp["patients"]
    assert len(pats) == 5

    p_key = pats[0]["patient_key"]
    st_resp = get_patient_twin_state(p_key)
    st_data = st_resp["state"]
    assert st_data["provenance"]["synthetic_data"] is False
    assert st_data["theta_bio"]["r_S"] > st_data["theta_bio"]["r_R"]

    feat_data = get_patient_multimodal_features(p_key)
    assert len(feat_data["tme_spatial_graph"]["nodes"]) > 20
    assert len(feat_data["knowledge_graph"]["nodes"]) > 5

    sim_data = run_patient_simulation(SimulationRequest(patient_key=p_key, horizon_days=90, policy_type="ATHENA_CQL"))
    assert len(sim_data["trajectory"]) > 10

    cf_data = run_patient_counterfactuals(CounterfactualRequest(patient_key=p_key, horizon_days=90, n_monte_carlo=15))
    assert len(cf_data["branches"]) == 4

    pol_data = recommend_cql_policy(PolicyRecommendRequest(patient_key=p_key))
    assert len(pol_data["action_probabilities"]) == 5
    assert len(pol_data["feature_attributions"]) == 6

    exp_data = get_experiment_registry()
    assert len(exp_data["ablation_ladder"]) == 7

    ui_resp = serve_observatory_ui()
    assert "ATHENA OBSERVATORY" in ui_resp.body.decode("utf-8")
