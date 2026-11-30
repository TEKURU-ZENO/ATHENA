"""ATHENA FastAPI Research & Simulation Gateway (`apps/api/athena_api/main.py`).

Exposes all REST endpoints specified in the ATHENA Implementation Blueprint:
- GET  /api/v1/health
- GET  /api/v1/cohorts
- GET  /api/v1/patients
- GET  /api/v1/patients/{patient_key}/state
- GET  /api/v1/patients/{patient_key}/features
- GET  /api/v1/patients/{patient_key}/knowledge-graph
- POST /api/v1/simulations
- POST /api/v1/counterfactuals
- POST /api/v1/policy/recommend
- GET  /api/v1/experiments
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_contracts import BiophysicalParameters
from athena_data import (
    PROCESSED_DIR,
    build_harmonized_real_cohorts,
    load_raw_manifest_sha256,
    verify_no_patient_leakage,
)
from athena_experiments import ARTIFACTS_DIR, run_full_ablation_and_validation_suite
from athena_knowledge import build_patient_knowledge_graph
from athena_rl import OfflineConservativeQLearningAgent
from athena_simulation import (
    make_policy_schedule,
    run_counterfactual_laboratory,
    simulate_mechanistic_trajectory,
)
from athena_twin import build_dynamic_patient_state
from athena_vision import construct_patient_tme_spatial_graph

app = FastAPI(
    title="ATHENA Computational Oncology & Digital Twin API",
    description="Adaptive Therapeutic & Health Intelligence through Evidence, Neurobiology and Autonomous Reasoning",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache of harmonized real external cohort & trained CQL agent
_COHORT_DF: pd.DataFrame | None = None
_LONG_DF: pd.DataFrame | None = None
_CQL_AGENT: OfflineConservativeQLearningAgent | None = None


def get_cohort_df() -> pd.DataFrame:
    global _COHORT_DF
    if _COHORT_DF is None:
        csv_path = PROCESSED_DIR / "harmonized_real_oncology_cohort.csv"
        if csv_path.exists():
            _COHORT_DF = pd.read_csv(csv_path)
        else:
            _COHORT_DF = build_harmonized_real_cohorts()
    return _COHORT_DF


def get_longitudinal_df() -> pd.DataFrame:
    global _LONG_DF
    if _LONG_DF is None:
        l_path = PROCESSED_DIR / "real_longitudinal_trajectories.csv"
        if not l_path.exists():
            build_harmonized_real_cohorts()
        _LONG_DF = pd.read_csv(l_path)
    return _LONG_DF


def get_cql_agent() -> OfflineConservativeQLearningAgent:
    global _CQL_AGENT
    if _CQL_AGENT is None:
        _CQL_AGENT = OfflineConservativeQLearningAgent(seed=42)
        df = get_cohort_df()
        train_rows = df[df["split_group"] == "train"].head(45)
        twin_list = []
        for _, r in train_rows.iterrows():
            st = build_dynamic_patient_state(r)
            twin_list.append((st.disease_burden_volume_cm3, st.lymphocyte_infiltration, st.theta_bio))
        ds = _CQL_AGENT.build_offline_clinical_transition_dataset(twin_list)
        _CQL_AGENT.train_cql(ds, epochs=35)
    return _CQL_AGENT


def find_patient_row(patient_key: str) -> pd.Series:
    df = get_cohort_df()
    matches = df[(df["patient_key"] == patient_key) | (df["submitter_id"] == patient_key)]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_key}' not found in real external cohort.")
    return matches.iloc[0]


class SimulationRequest(BaseModel):
    patient_key: str
    horizon_days: int = Field(default=180, ge=14, le=365)
    policy_type: str = Field(default="ATHENA_CQL", description="MTD | AT50 | ATHENA_CQL | OBSERVATION")
    cycle_days: int = Field(default=14, ge=1, le=28)
    override_r0_fraction: float | None = Field(default=None, ge=0.005, le=0.90)
    override_initial_volume_cm3: float | None = Field(default=None, ge=1.0, le=250.0)


class CounterfactualRequest(BaseModel):
    patient_key: str
    horizon_days: int = Field(default=180, ge=30, le=365)
    n_monte_carlo: int = Field(default=60, ge=10, le=500)
    override_r0_fraction: float | None = Field(default=None, ge=0.005, le=0.90)
    override_initial_volume_cm3: float | None = Field(default=None, ge=1.0, le=250.0)


class PolicyRecommendRequest(BaseModel):
    patient_key: str | None = None
    burden_ratio: float = Field(default=1.0, ge=0.05, le=3.0)
    resistant_fraction: float = Field(default=0.18, ge=0.001, le=0.99)
    immune_infiltration: float = Field(default=0.16, ge=0.0, le=1.0)
    c_peri: float = Field(default=0.25, ge=0.0, le=3.0)
    toxicity: float = Field(default=0.12, ge=0.0, le=2.0)
    uq_width: float = Field(default=0.14, ge=0.01, le=1.5)


@app.get("/", response_class=HTMLResponse)
def serve_observatory_ui() -> HTMLResponse:
    html_path = ROOT / "apps" / "web" / "public" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Observatory UI not found")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/v1/health")
def health_check() -> dict[str, Any]:
    df = get_cohort_df()
    return {
        "status": "healthy",
        "service": "ATHENA Computational Oncology Gateway",
        "version": "1.0.0",
        "synthetic_data": False,
        "manifest_sha256": load_raw_manifest_sha256(),
        "total_real_patients_loaded": len(df),
    }


@app.get("/api/v1/cohorts")
def list_cohorts() -> dict[str, Any]:
    df = get_cohort_df()
    audit = verify_no_patient_leakage(df)
    manifest_path = ROOT / "data" / "manifests" / "raw_data_manifest.json"
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {
        "synthetic_data": False,
        "cohort_audit": audit,
        "raw_manifest": raw_manifest,
    }


@app.get("/api/v1/patients")
def list_patients(
    cohort: str | None = Query(default=None),
    split_group: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=500),
) -> dict[str, Any]:
    df = get_cohort_df()
    sub = df
    if cohort:
        sub = sub[sub["cohort"].str.upper() == cohort.upper()]
    if split_group:
        sub = sub[sub["split_group"].str.lower() == split_group.lower()]

    records = []
    for _, row in sub.head(limit).iterrows():
        st = build_dynamic_patient_state(row)
        records.append({
            "patient_key": st.patient_key,
            "submitter_id": st.submitter_id,
            "cohort": st.cohort,
            "split_group": row["split_group"],
            "age_years": st.age_years,
            "stage": st.stage,
            "vital_status": st.vital_status,
            "observed_time_days": st.observed_time_days,
            "disease_burden_volume_cm3": st.disease_burden_volume_cm3,
            "resistant_fraction": st.resistant_fraction,
            "lymphocyte_infiltration": st.lymphocyte_infiltration,
            "driver_mutations": st.driver_mutations,
            "provenance": st.provenance.model_dump(),
        })
    return {
        "total_matching": len(sub),
        "returned": len(records),
        "patients": records,
    }


@app.get("/api/v1/patients/{patient_key}/state")
def get_patient_twin_state(patient_key: str) -> dict[str, Any]:
    row = find_patient_row(patient_key)
    state = build_dynamic_patient_state(row)
    long_df = get_longitudinal_df()
    obs_history = long_df[long_df["patient_key"] == state.patient_key].to_dict(orient="records")
    return {
        "state": state.model_dump(),
        "observed_longitudinal_history": obs_history,
    }


@app.get("/api/v1/patients/{patient_key}/features")
def get_patient_multimodal_features(patient_key: str) -> dict[str, Any]:
    row = find_patient_row(patient_key)
    state = build_dynamic_patient_state(row)
    tme_graph = construct_patient_tme_spatial_graph(row, n_cells=52)
    kg = build_patient_knowledge_graph(row)
    return {
        "patient_key": state.patient_key,
        "submitter_id": state.submitter_id,
        "cohort": state.cohort,
        "wsi_file_id": row["wsi_file_id"],
        "tme_spatial_graph": {
            "immune_synapse_ratio": tme_graph["immune_synapse_ratio"],
            "stromal_barrier_ratio": tme_graph["stromal_barrier_ratio"],
            "nodes": tme_graph["nodes"],
            "edges": tme_graph["edges"],
        },
        "omics_profile": {
            "driver_mutations": state.driver_mutations,
            "tmb_nonsynonymous": float(row["tmb_nonsynonymous"]),
            "fraction_genome_altered": float(row["fraction_genome_altered"]),
            "pathway_activations": state.pathway_activations,
        },
        "knowledge_graph": kg,
        "provenance": state.provenance.model_dump(),
    }


@app.post("/api/v1/simulations")
def run_patient_simulation(req: SimulationRequest) -> dict[str, Any]:
    row = find_patient_row(req.patient_key)
    state = build_dynamic_patient_state(row)
    params = state.theta_bio
    if req.override_r0_fraction is not None:
        params = params.model_copy(update={"R0_fraction": req.override_r0_fraction})
    v0 = req.override_initial_volume_cm3 if req.override_initial_volume_cm3 is not None else state.disease_burden_volume_cm3

    if req.policy_type.upper() == "ATHENA_CQL":
        agent = get_cql_agent()
        sched_fn = agent.make_simulation_schedule(immune_infiltration=state.lymphocyte_infiltration)
    else:
        sched_fn = make_policy_schedule(req.policy_type)

    sim_out = simulate_mechanistic_trajectory(
        initial_volume_cm3=v0,
        params=params,
        horizon_days=req.horizon_days,
        dose_schedule_fn=sched_fn,
        cycle_days=req.cycle_days,
    )
    return {
        "patient_key": state.patient_key,
        "submitter_id": state.submitter_id,
        "policy_type": req.policy_type,
        "biophysical_parameters": params.model_dump(),
        "initial_volume_cm3": round(v0, 3),
        "final_volume_cm3": round(sim_out["final_volume"], 3),
        "volume_change_pct": round(sim_out["volume_change_pct"], 2),
        "final_resistant_fraction": round(sim_out["final_resistant_fraction"], 4),
        "peak_toxicity": round(sim_out["peak_toxicity"], 4),
        "ttp_days": sim_out["ttp_days"],
        "progressed": sim_out["progressed"],
        "trajectory": [pt.model_dump() for pt in sim_out["trajectory"]],
        "provenance": state.provenance.model_dump(),
    }


@app.post("/api/v1/counterfactuals")
def run_patient_counterfactuals(req: CounterfactualRequest) -> dict[str, Any]:
    row = find_patient_row(req.patient_key)
    state = build_dynamic_patient_state(row)
    params = state.theta_bio
    if req.override_r0_fraction is not None:
        params = params.model_copy(update={"R0_fraction": req.override_r0_fraction})
    v0 = req.override_initial_volume_cm3 if req.override_initial_volume_cm3 is not None else state.disease_burden_volume_cm3

    branches = run_counterfactual_laboratory(
        initial_volume_cm3=v0,
        params=params,
        horizon_days=req.horizon_days,
        n_monte_carlo=req.n_monte_carlo,
    )
    return {
        "patient_key": state.patient_key,
        "submitter_id": state.submitter_id,
        "initial_volume_cm3": round(v0, 3),
        "biophysical_parameters": params.model_dump(),
        "n_monte_carlo_iterations": req.n_monte_carlo,
        "branches": [b.model_dump() for b in branches],
        "provenance": state.provenance.model_dump(),
    }


@app.post("/api/v1/policy/recommend")
def recommend_cql_policy(req: PolicyRecommendRequest) -> dict[str, Any]:
    agent = get_cql_agent()
    if req.patient_key:
        row = find_patient_row(req.patient_key)
        st = build_dynamic_patient_state(row)
        rec = agent.recommend_action(
            burden_ratio=1.0,
            resistant_fraction=st.resistant_fraction,
            immune_infiltration=st.lymphocyte_infiltration,
            uq_width=st.uncertainty_cqr.interval_width / max(1.0, st.disease_burden_volume_cm3),
        )
        rec["patient_key"] = st.patient_key
        rec["submitter_id"] = st.submitter_id
        return rec

    return agent.recommend_action(
        burden_ratio=req.burden_ratio,
        resistant_fraction=req.resistant_fraction,
        immune_infiltration=req.immune_infiltration,
        c_peri=req.c_peri,
        toxicity=req.toxicity,
        uq_width=req.uq_width,
    )


@app.get("/api/v1/experiments")
def get_experiment_registry() -> dict[str, Any]:
    report_path = ARTIFACTS_DIR / "ablation_benchmark_report.json"
    if not report_path.exists():
        return run_full_ablation_and_validation_suite(seed=42)
    return json.loads(report_path.read_text(encoding="utf-8"))
