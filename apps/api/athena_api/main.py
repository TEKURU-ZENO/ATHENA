"""ATHENA FastAPI Research & Simulation Gateway (Phase 2 Remediated).

Serves:
- Observed real external cohort records (`PatientRecord` with explicit null missingness)
- Derived real-pixel WSI nuclei + Delaunay spatial graphs (`DERIVED_FROM_OBSERVED`)
- Explicit `PRIOR_HEURISTIC` / `SIMULATED_MECHANISTIC` ODE counterfactuals
- Pre-trained `SIMULATOR_TRAINED` CQL policy evaluations (never trained lazily on HTTP request)
- Phase 2 nested-CV L0-L4 & Simulator RL experiment registry
- Localhost-restricted CORS.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_contracts import ProvenanceOrigin
from athena_data import (
    PROCESSED_DIR,
    build_harmonized_real_cohorts,
    load_raw_manifest_sha256,
    missingness_report,
)
from athena_experiments import ARTIFACTS_DIR, run_full_phase2_benchmark
from athena_knowledge import build_patient_knowledge_graph, build_typed_knowledge_graph
from athena_registry import (
    CapabilityGateLockedError,
    WorkstreamGateLockedError,
    evaluate_capability_gates,
    evaluate_workstream_gates,
    load_hypothesis_registry,
    require_capability,
    require_ws1_to_ws4_gates,
)
from athena_rl import CQLAgent, build_simulator_dataset, state_vector
from athena_simulation import (
    build_prior_identifiability_report,
    local_identifiability,
    named_policy,
    run_counterfactual_laboratory,
    simulate,
)
from athena_twin import build_patient_record, get_prior_simulator_params
from athena_vision import load_patient_graph

_STATE: dict[str, Any] = {}


def _ensure_loaded() -> None:
    if "cohort_df" not in _STATE:
        csv_path = PROCESSED_DIR / "harmonized_real_oncology_cohort.csv"
        _STATE["cohort_df"] = pd.read_csv(csv_path) if csv_path.exists() else build_harmonized_real_cohorts()
    if "cql_oracle" not in _STATE:
        ds_orc = build_simulator_dataset(n_patients=60, variant="oracle", seed=42)
        _STATE["cql_oracle"] = CQLAgent("oracle", alpha_cql=1.0).fit(ds_orc, steps=1800, seed=42)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_loaded()
    yield


app = FastAPI(
    title="ATHENA Computational Oncology Research Gateway (Phase 2)",
    description="Strictly provenance-separated external LUAD cohort analytics & mechanistic simulator.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def get_cohort_df() -> pd.DataFrame:
    _ensure_loaded()
    return _STATE["cohort_df"]


def get_oracle_cql() -> CQLAgent:
    _ensure_loaded()
    return _STATE["cql_oracle"]


def find_patient_row(patient_key: str) -> pd.Series:
    df = get_cohort_df()
    matches = df[(df["patient_key"] == patient_key) | (df["submitter_id"] == patient_key)]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_key}' not found in LUAD cohort.")
    return matches.iloc[0]


class SimulationRequest(BaseModel):
    patient_key: str
    horizon_days: int = Field(default=360, ge=14, le=720)
    policy_type: str = Field(default="AT50", description="MTD | AT50 | OBSERVATION | CQL_ORACLE_SIM")
    override_r0_fraction: float | None = Field(default=None, ge=0.005, le=0.90)
    override_initial_volume_cm3: float = Field(default=40.0, ge=1.0, le=250.0)


class CounterfactualRequest(BaseModel):
    patient_key: str
    horizon_days: int = Field(default=360, ge=28, le=720)
    n_monte_carlo: int = Field(default=50, ge=10, le=200)
    override_r0_fraction: float | None = Field(default=None, ge=0.005, le=0.90)
    override_initial_volume_cm3: float = Field(default=40.0, ge=1.0, le=250.0)


class PolicyRecommendRequest(BaseModel):
    burden_ratio: float = Field(default=1.0, ge=0.05, le=3.0)
    burden_ratio_change: float = Field(default=0.0, ge=-1.0, le=1.0)
    toxicity: float = Field(default=0.10, ge=0.0, le=3.0)
    last_dose: float = Field(default=0.5, ge=0.0, le=1.0)
    resistant_fraction: float = Field(default=0.18, ge=0.0, le=1.0)


class EvidenceQueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=8, ge=1, le=25)
    source_types: list[str] | None = None
    origins: list[str] | None = None
    verified_only: bool = False


class HypothesisProposeRequest(BaseModel):
    prompt: str = Field(..., min_length=4)
    biological_scope: str = Field(default="LUAD")
    distinguishing_novelty_note: str = Field(default="")


class ExperimentDesignRequest(BaseModel):
    prompt: str = Field(..., min_length=4)
    runner_id: str = Field(default="molecular_pathway_disagreement_audit")
    dataset_requests: list[tuple[str, str]] | None = None
    seed: int = Field(default=42, ge=0, le=999999)
    requires_gpu: bool = False
    max_wall_sec: int = Field(default=120, ge=5, le=3600)


class ResearchSessionRequest(BaseModel):
    prompt: str = Field(..., min_length=4)
    permission_mode: str = Field(default="READ_ONLY_EXPLORATION")
    seed: int = Field(default=42, ge=0, le=999999)
    runner_id: str | None = None
    requires_gpu: bool = False


class SessionApprovalRequest(BaseModel):
    approver_id: str = Field(..., min_length=2)
    decision: str = Field(default="APPROVED")
    rationale: str = Field(default="")


class AssistantQueryRequest(BaseModel):
    prompt: str = Field(..., min_length=3)
    permission_mode: str = Field(default="READ_ONLY_EXPLORATION")
    seed: int = Field(default=42, ge=0, le=999999)


@app.get("/", response_class=HTMLResponse)
def serve_observatory_ui() -> HTMLResponse:
    html_path = ROOT / "apps" / "web" / "public" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Observatory UI not found")
    csp = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://cdnjs.cloudflare.com; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "frame-ancestors 'none'"
    )
    return HTMLResponse(
        content=html_path.read_text(encoding="utf-8"),
        headers={
            "Content-Security-Policy": csp,
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
        },
    )


@app.get("/api/v1/health")
def health_check() -> dict[str, Any]:
    df = get_cohort_df()
    return {
        "status": "healthy",
        "version": "2.0.0-phase2",
        "manifest_sha256": load_raw_manifest_sha256(),
        "total_luad_patients": len(df),
        "real_wsi_matched_patients": int((df["has_wsi_features"] == 1).sum()),
        "omics_profiled_patients": int((df["omics_profiled"] == 1).sum()),
    }


@app.get("/api/v1/cohorts")
def list_cohorts() -> dict[str, Any]:
    df = get_cohort_df()
    miss = missingness_report(df)
    manifest_path = ROOT / "data" / "manifests" / "raw_data_manifest.json"
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {
        "cohorts": df["cohort"].value_counts().to_dict(),
        "total_patients": len(df),
        "missingness": miss.to_dict(orient="records"),
        "raw_manifest": raw_manifest,
    }


@app.get("/api/v1/patients")
def list_patients(
    cohort: str | None = Query(default=None),
    wsi_only: bool = Query(default=False),
    limit: int = Query(default=80, ge=1, le=550),
) -> dict[str, Any]:
    df = get_cohort_df()
    sub = df
    if cohort:
        sub = sub[sub["cohort"].str.upper() == cohort.upper()]
    if wsi_only:
        sub = sub[sub["has_wsi_features"] == 1]

    # Put real-WSI matched patients first so researchers immediately see genuine WSI cellular graphs
    sub = sub.sort_values(by=["has_wsi_features", "omics_profiled"], ascending=[False, False])
    records = [build_patient_record(row).model_dump() for _, row in sub.head(limit).iterrows()]
    return {"total_matching": len(sub), "returned": len(records), "patients": records}


@app.get("/api/v1/patients/{patient_key}/state")
def get_patient_state(patient_key: str) -> dict[str, Any]:
    row = find_patient_row(patient_key)
    rec = build_patient_record(row)
    prior_theta = get_prior_simulator_params(row.to_dict(), v0=40.0)
    ident = local_identifiability(v0=40.0, p=prior_theta)
    ident_report = build_prior_identifiability_report(v0=40.0, p=prior_theta)
    return {
        "patient_record": rec.model_dump(),
        "simulator_prior_theta": {
            "origin": ProvenanceOrigin.PRIOR_HEURISTIC,
            "warning": "Hand-specified biological prior; NOT fitted to longitudinal measurements for this patient.",
            "parameters": prior_theta.model_dump(),
            "local_identifiability_condition_number": round(ident["condition_number"], 2),
        },
        "identifiability_report": ident_report.model_dump(mode="json"),
    }


@app.get("/api/v1/patients/{patient_key}/features")
def get_patient_features(patient_key: str) -> dict[str, Any]:
    row = find_patient_row(patient_key)
    rec = build_patient_record(row)
    wsi_graph = load_patient_graph(rec.submitter_id)
    kg = build_patient_knowledge_graph(row)
    return {
        "patient_key": rec.patient_key,
        "submitter_id": rec.submitter_id,
        "cohort": rec.cohort,
        "wsi_spatial_graph": wsi_graph,  # None if no full-res tile was downloaded
        "pathology_features": rec.pathology_features,
        "driver_mutations": rec.driver_mutations,
        "knowledge_graph": kg,
        "provenance": rec.provenance.model_dump(),
    }


@app.post("/api/v1/simulations")
def run_simulation(req: SimulationRequest) -> dict[str, Any]:
    row = find_patient_row(req.patient_key)
    rec = build_patient_record(row)
    params = get_prior_simulator_params(row.to_dict(), v0=req.override_initial_volume_cm3)
    if req.override_r0_fraction is not None:
        params = params.model_copy(update={"R0_fraction": req.override_r0_fraction})

    if req.policy_type.upper() == "CQL_ORACLE_SIM":
        agent = get_oracle_cql()
        prev_r = {"v": 1.0}

        def sched(obs: dict[str, float]) -> float:
            from athena_rl import ACTIONS, CYCLE_DAYS, N_CYCLES
            t_rem = max(0.0, 1.0 - obs.get("day", 0.0) / float(N_CYCLES * CYCLE_DAYS))
            s = state_vector(obs, prev_r["v"], "oracle", time_remaining=t_rem)
            prev_r["v"] = obs["burden_ratio"]
            return ACTIONS[agent.act(s)]

        policy_origin = "SIMULATOR_TRAINED"
    else:
        sched = named_policy(req.policy_type)
        policy_origin = "SIMULATED_MECHANISTIC"

    sim = simulate(req.override_initial_volume_cm3, params, sched, horizon_days=req.horizon_days)
    traj = [
        {
            "day": float(t),
            "total_burden": round(float(y[0] + y[1]), 4),
            "sensitive_burden": round(float(y[0]), 4),
            "resistant_burden": round(float(y[1]), 4),
            "resistant_fraction": round(float(y[1] / max(y[0] + y[1], 1e-9)), 4),
            "c_cent": round(float(y[2]), 4),
            "c_peri": round(float(y[3]), 4),
            "dose_intensity": float(u),
            "cumulative_toxicity": round(float(y[4]), 4),
        }
        for t, y, u in sim["trajectory"]
    ]
    return {
        "patient_key": rec.patient_key,
        "origin": policy_origin,
        "parameter_origin": ProvenanceOrigin.PRIOR_HEURISTIC,
        "policy_type": req.policy_type,
        "ttp_days": sim["ttp_days"],
        "progressed": sim["progressed"],
        "final_burden_ratio": round(sim["final_burden_ratio"], 4),
        "final_resistant_fraction": round(sim["final_resistant_fraction"], 4),
        "peak_toxicity": round(sim["peak_toxicity"], 4),
        "trajectory": traj,
    }


@app.post("/api/v1/counterfactuals")
def run_counterfactuals(req: CounterfactualRequest) -> dict[str, Any]:
    row = find_patient_row(req.patient_key)
    rec = build_patient_record(row)
    params = get_prior_simulator_params(row.to_dict(), v0=req.override_initial_volume_cm3)
    if req.override_r0_fraction is not None:
        params = params.model_copy(update={"R0_fraction": req.override_r0_fraction})

    agent = get_oracle_cql()
    prev_r = {"v": 1.0}
    from athena_rl import ACTIONS, CYCLE_DAYS, N_CYCLES

    def cql_orc_fn(obs: dict[str, float]) -> float:
        t_rem = max(0.0, 1.0 - obs.get("day", 0.0) / float(N_CYCLES * CYCLE_DAYS))
        s = state_vector(obs, prev_r["v"], "oracle", time_remaining=t_rem)
        prev_r["v"] = obs["burden_ratio"]
        return ACTIONS[agent.act(s)]

    branches = run_counterfactual_laboratory(
        v0=req.override_initial_volume_cm3,
        center=params,
        horizon_days=req.horizon_days,
        n_monte_carlo=req.n_monte_carlo,
        extra_policies={"CQL_ORACLE_SIM": cql_orc_fn},
    )
    return {
        "patient_key": rec.patient_key,
        "origin": ProvenanceOrigin.SIMULATED_MECHANISTIC,
        "parameter_origin": ProvenanceOrigin.PRIOR_HEURISTIC,
        "branches": [b.model_dump() for b in branches],
    }


@app.post("/api/v1/policy/recommend")
def recommend_simulator_policy(req: PolicyRecommendRequest) -> dict[str, Any]:
    agent = get_oracle_cql()
    obs = {
        "burden_ratio": req.burden_ratio,
        "toxicity": req.toxicity,
        "last_dose": req.last_dose,
        "resistant_fraction": req.resistant_fraction,
    }
    s = state_vector(obs, req.burden_ratio - req.burden_ratio_change, "oracle")
    exp = agent.explain(s)
    exp["warning"] = "SIMULATOR_TRAINED CQL(H) oracle policy; not trained on clinical treatment histories and not for clinical use."
    return exp


@app.get("/api/v1/registry")
def get_hypothesis_registry() -> dict[str, Any]:
    registry = load_hypothesis_registry()
    gates = evaluate_workstream_gates()
    audit_path = ARTIFACTS_DIR / "longitudinal_feasibility_audit.json"
    longitudinal_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    return {
        "phase": "3.0-governance",
        "provenance_origins": [o.value for o in ProvenanceOrigin],
        "gates": gates,
        "hypotheses": [spec.model_dump(mode="json") for spec in registry.values()],
        "longitudinal_feasibility_audit": longitudinal_audit,
    }


@app.get("/api/v1/capabilities")
def get_capability_gates() -> dict[str, Any]:
    report = evaluate_capability_gates()
    report["provenance_origins"] = [o.value for o in ProvenanceOrigin]
    return report


@app.get("/api/v1/knowledge/graph")
def get_biological_knowledge_graph() -> dict[str, Any]:
    kg = build_typed_knowledge_graph()
    return {
        "audit": kg.audit_provenance(),
        "entities": [e.model_dump(mode="json") for e in kg.entities.values()],
        "edges": [e.model_dump(mode="json") for e in kg.edges],
    }


@app.get("/api/v1/patients/{patient_key}/timeline")
def get_patient_timeline(patient_key: str) -> dict[str, Any]:
    try:
        cap = require_capability("LONGITUDINAL_STATE_FORECAST_VALIDATED", action="Patient longitudinal timeline")
    except CapabilityGateLockedError as exc:
        raise HTTPException(status_code=423, detail=str(exc)) from exc
    from athena_longitudinal.p4_longitudinal import build_patient_timelines

    if "timelines_by_key" not in _STATE:
        _STATE["timelines_by_key"] = {tl.patient_key: tl for tl in build_patient_timelines(min_observations=1)}
    tl = _STATE["timelines_by_key"].get(patient_key)
    if tl is None:
        raise HTTPException(status_code=404, detail=f"No longitudinal timeline found for '{patient_key}'")
    return {
        "capability_gate": cap["capability_id"],
        "semantic_guard": "Categorical disease-response timeline only; no tumour-growth kinetics.",
        "timeline": tl.model_dump(mode="json"),
    }


@app.get("/api/v1/patients/{patient_key}/twin/state")
def get_probabilistic_twin_state(patient_key: str) -> dict[str, Any]:
    """Probabilistic Patient-State Model — Categorical Longitudinal Evidence (Findings 1-3 hardened).

    Enforces `LONGITUDINAL_STATE_FORECAST_VALIDATED` (HTTP 423 when locked) and replays the
    patient's actual dated `PatientTimeline` deterministically rather than returning a baseline-only snapshot.
    """
    try:
        cap = require_capability(
            "LONGITUDINAL_STATE_FORECAST_VALIDATED",
            action="Probabilistic Patient-State Model (Categorical Longitudinal Evidence)",
        )
    except CapabilityGateLockedError as exc:
        raise HTTPException(status_code=423, detail=str(exc)) from exc

    row = find_patient_row(patient_key)
    rec = build_patient_record(row)
    from athena_longitudinal import fit_ctmc, load_trajectories
    from athena_longitudinal.p4_longitudinal import build_patient_timelines
    from athena_twin.p4_probabilistic_twin import StateUpdateEngine, build_patient_state_from_timeline

    if "twin_ctmc_fit" not in _STATE:
        _STATE["twin_ctmc_fit"] = fit_ctmc(load_trajectories(min_observations=2))
    if "timelines_by_key" not in _STATE:
        _STATE["timelines_by_key"] = {tl.patient_key: tl for tl in build_patient_timelines(min_observations=1)}

    engine = StateUpdateEngine(ctmc_fit=_STATE["twin_ctmc_fit"])
    clin = {
        "age_years": rec.age_years,
        "sex": rec.sex,
        "stage_numeric": rec.stage_numeric,
        "cohort": rec.cohort,
    }
    mol = {"driver_mutations": rec.driver_mutations} if rec.driver_mutations is not None else None
    path = rec.pathology_features if rec.pathology_features is not None else None
    tl = _STATE["timelines_by_key"].get(rec.patient_key)

    est, history = build_patient_state_from_timeline(
        engine,
        patient_key=rec.patient_key,
        clinical_state=clin,
        timeline=tl,
        molecular_state=mol,
        pathology_state=path,
    )
    return {
        "patient_key": rec.patient_key,
        "model_name": "Probabilistic Patient-State Model — Categorical Longitudinal Evidence",
        "model_version": "p4.1-categorical-ctmc-h2.3",
        "scope_disclaimer": (
            "Categorical longitudinal response state estimation only; NOT an empirically validated "
            "mechanistic tumour digital twin."
        ),
        "capability_gate_verified": cap["capability_id"],
        "last_evidence_timestamp_day": est.timestamp_day,
        "version_count": len(history),
        "forecast_horizon_days": 365.0 if est.longitudinal_response_state is not None else None,
        "modality_availability": {
            "available": est.available_modalities,
            "missing": est.missing_modalities,
        },
        "state_estimate": est.model_dump(mode="json"),
        "provenance_origins": [o.value for o in est.provenance_origins],
    }


@app.post("/api/v1/evidence/query")
def query_scientific_evidence(req: EvidenceQueryRequest) -> dict[str, Any]:
    """Read-only Phase 5.0 hybrid evidence retrieval over ATHENA artifacts, registry, and KG."""
    from athena_intelligence.evidence_engine import build_default_evidence_engine

    if "p5_evidence_engine" not in _STATE:
        _STATE["p5_evidence_engine"] = build_default_evidence_engine()
    retriever, _ = _STATE["p5_evidence_engine"]
    out = retriever.retrieve(
        req.query,
        top_k=req.top_k,
        source_types=req.source_types,
        origins=req.origins,
        verified_only=req.verified_only,
    )
    out["access_scope"] = "READ_ONLY_EVIDENCE_RETRIEVAL"
    return out


@app.get("/api/v1/evidence/ledger")
def get_evidence_ledger_summary() -> dict[str, Any]:
    """Return Phase 5.0 versioned evidence ledger integrity, claims, and open conflicts."""
    from athena_intelligence.evidence_engine import build_default_evidence_engine

    if "p5_evidence_engine" not in _STATE:
        _STATE["p5_evidence_engine"] = build_default_evidence_engine()
    _, ledger = _STATE["p5_evidence_engine"]
    return {
        "integrity": ledger.verify_integrity(),
        "claims": [c.model_dump(mode="json") for c in ledger.claims.values()],
        "conflicts": [c.model_dump(mode="json") for c in ledger.conflicts.values()],
        "relationships": [r.model_dump(mode="json") for r in ledger.relationships],
    }


@app.get("/api/v1/evidence/ledger/{claim_id:path}")
def get_evidence_claim_lineage(claim_id: str) -> dict[str, Any]:
    """Trace one claim ID to its verified supporting and contradicting EvidenceRecords."""
    from athena_intelligence.evidence_engine import build_default_evidence_engine

    if "p5_evidence_engine" not in _STATE:
        _STATE["p5_evidence_engine"] = build_default_evidence_engine()
    _, ledger = _STATE["p5_evidence_engine"]
    claim = ledger.claims.get(claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail=f"Claim '{claim_id}' not found in evidence ledger.")
    return {
        "claim": claim.model_dump(mode="json"),
        "supporting_records": [
            ledger.records[rid].model_dump(mode="json")
            for rid in claim.supporting_record_ids
            if rid in ledger.records
        ],
        "contradicting_records": [
            ledger.records[rid].model_dump(mode="json")
            for rid in claim.contradicting_record_ids
            if rid in ledger.records
        ],
    }


@app.post("/api/v1/hypotheses/propose")
def propose_scientific_hypothesis(req: HypothesisProposeRequest) -> dict[str, Any]:
    """Phase 5.1: Propose a falsifiable, confounder-checked ScientificHypothesis."""
    from athena_intelligence.evidence_engine import build_default_evidence_engine
    from athena_intelligence.hypothesis_engine import generate_hypothesis_from_question
    from athena_intelligence.scientific_memory import ScientificMemoryStore

    if "p5_evidence_engine" not in _STATE:
        _STATE["p5_evidence_engine"] = build_default_evidence_engine()
    if "p5_memory" not in _STATE:
        _STATE["p5_memory"] = ScientificMemoryStore.load()
    retriever, ledger = _STATE["p5_evidence_engine"]
    question, hyp = generate_hypothesis_from_question(
        req.prompt,
        biological_scope=req.biological_scope,
        distinguishing_novelty_note=req.distinguishing_novelty_note,
        retriever=retriever,
        ledger=ledger,
        memory_records=_STATE["p5_memory"].records,
    )
    return {
        "question": question.model_dump(mode="json"),
        "hypothesis": hyp.model_dump(mode="json"),
    }


@app.post("/api/v1/experiments/design")
def design_registered_experiment(req: ExperimentDesignRequest) -> dict[str, Any]:
    """Phase 5.2: Design and freeze a pre-registered ExperimentSpecification with consumed-split locks."""
    from athena_intelligence.evidence_engine import build_default_evidence_engine
    from athena_intelligence.experiment_designer import design_experiment_specification
    from athena_intelligence.hypothesis_engine import generate_hypothesis_from_question
    from athena_intelligence.scientific_memory import ScientificMemoryStore

    if "p5_evidence_engine" not in _STATE:
        _STATE["p5_evidence_engine"] = build_default_evidence_engine()
    if "p5_memory" not in _STATE:
        _STATE["p5_memory"] = ScientificMemoryStore.load()
    retriever, ledger = _STATE["p5_evidence_engine"]
    _, hyp = generate_hypothesis_from_question(
        req.prompt,
        retriever=retriever,
        ledger=ledger,
        memory_records=_STATE["p5_memory"].records,
    )
    spec = design_experiment_specification(
        hyp,
        dataset_requests=req.dataset_requests,
        runner_id=req.runner_id,
        seed=req.seed,
        requires_gpu=req.requires_gpu,
        max_wall_sec=req.max_wall_sec,
    )
    return {
        "hypothesis": hyp.model_dump(mode="json"),
        "experiment_specification": spec.model_dump(mode="json"),
    }


def _get_orchestrator() -> Any:
    from athena_intelligence.evidence_engine import build_default_evidence_engine
    from athena_intelligence.scientific_memory import ScientificMemoryStore
    from athena_orchestration import ResearchOrchestrator

    if "p5_evidence_engine" not in _STATE:
        _STATE["p5_evidence_engine"] = build_default_evidence_engine()
    if "p5_memory" not in _STATE:
        _STATE["p5_memory"] = ScientificMemoryStore.load()
    if "p5_orchestrator" not in _STATE:
        retriever, ledger = _STATE["p5_evidence_engine"]
        _STATE["p5_orchestrator"] = ResearchOrchestrator(
            retriever=retriever,
            ledger=ledger,
            memory=_STATE["p5_memory"],
        )
    return _STATE["p5_orchestrator"]


@app.post("/api/v1/research/sessions")
def create_research_session(req: ResearchSessionRequest) -> dict[str, Any]:
    """Phase 5.3: Start a bounded LangGraph multi-agent research session."""
    from athena_contracts import PermissionMode

    try:
        mode = PermissionMode(req.permission_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid permission_mode '{req.permission_mode}'.") from exc
    orch = _get_orchestrator()
    sess, report = orch.run_session(
        req.prompt,
        permission_mode=mode,
        seed=req.seed,
        runner_id=req.runner_id,
        requires_gpu=req.requires_gpu,
        persist=True,
    )
    return {
        "session": sess.model_dump(mode="json"),
        "falsification_report": report.model_dump(mode="json") if report else None,
        "uses_langgraph": orch.uses_langgraph,
    }


@app.post("/api/v1/research/sessions/{session_id}/approve")
def approve_research_session(session_id: str, req: SessionApprovalRequest) -> dict[str, Any]:
    """Phase 5.3: Record human approval or rejection for an interrupted session."""
    orch = _get_orchestrator()
    try:
        sess, report = orch.approve_session(
            session_id,
            approver_id=req.approver_id,
            decision=req.decision,
            rationale=req.rationale,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "session": sess.model_dump(mode="json"),
        "falsification_report": report.model_dump(mode="json") if report else None,
    }


@app.post("/api/v1/research/sessions/{session_id}/replay")
def replay_research_session(session_id: str) -> dict[str, Any]:
    """Phase 5.3: Deterministically replay a recorded session from its receipts and verify hashes."""
    orch = _get_orchestrator()
    try:
        sess = orch.load_session(session_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return orch.replay_session(sess)


@app.get("/api/v1/memory/lineage")
def get_scientific_memory_lineage(
    hypothesis_id: str | None = Query(default=None),
    verdict: str | None = Query(default=None),
    keyword: str | None = Query(default=None),
    consumed_dataset: str | None = Query(default=None),
) -> dict[str, Any]:
    """Phase 5.5: Query cumulative scientific memory lineage and verify SHA-256 chain integrity."""
    from athena_intelligence.scientific_memory import ScientificMemoryStore

    if "p5_memory" not in _STATE:
        _STATE["p5_memory"] = ScientificMemoryStore.load()
    store = _STATE["p5_memory"]
    matches = store.query_lineage(
        hypothesis_id=hypothesis_id if isinstance(hypothesis_id, str) else None,
        verdict=verdict if isinstance(verdict, str) else None,
        keyword=keyword if isinstance(keyword, str) else None,
        consumed_dataset=consumed_dataset if isinstance(consumed_dataset, str) else None,
    )
    return {
        "integrity": store.verify_memory_integrity(),
        "total_matching": len(matches),
        "records": [r.model_dump(mode="json") for r in matches],
    }


@app.post("/api/v1/assistant/query")
def query_restricted_research_assistant(req: AssistantQueryRequest) -> dict[str, Any]:
    """Phase 5.6: Capability-gated Restricted Research Assistant (returns HTTP 423 if locked)."""
    from athena_contracts import PermissionMode
    from athena_intelligence.research_assistant import RestrictedResearchAssistant

    try:
        mode = PermissionMode(req.permission_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid permission_mode '{req.permission_mode}'.") from exc

    orch = _get_orchestrator()
    assistant = RestrictedResearchAssistant(
        retriever=orch.retriever,
        ledger=orch.ledger,
        memory=orch.memory,
        orchestrator=orch,
    )
    try:
        return assistant.answer_query(req.prompt, permission_mode=mode, seed=req.seed, persist_session=False)
    except CapabilityGateLockedError as exc:
        raise HTTPException(status_code=423, detail=str(exc)) from exc


@app.get("/api/v1/causal/target-trial")
def get_causal_target_trial_diagnostics() -> dict[str, Any]:
    """Phase 6.5 (P6-501..P6-506): Capability-gated Target-Trial, DAG, Overlap, SMD, ESS & Sensitivity view."""
    try:
        cap = require_capability(
            "CAUSAL_ESTIMATION_RESEARCH_READY",
            action="Phase 6 Causal Target-Trial Diagnostics",
        )
    except CapabilityGateLockedError as exc:
        raise HTTPException(status_code=423, detail=str(exc)) from exc

    from athena_causal.estimands import build_default_luad_target_trial

    spec = build_default_luad_target_trial()
    p61_path = ARTIFACTS_DIR / "p6_h1_1_causal_target_trial_report.json"
    p62_path = ARTIFACTS_DIR / "p6_h2_1_longitudinal_msm_report.json"
    p61 = json.loads(p61_path.read_text(encoding="utf-8")) if p61_path.exists() else {}
    p62 = json.loads(p62_path.read_text(encoding="utf-8")) if p62_path.exists() else {}
    caps = evaluate_capability_gates()
    return {
        "capability_gate_verified": cap["capability_id"],
        "research_only_warning": "RESEARCH USE ONLY — NO CLINICAL TREATMENT RECOMMENDATIONS OR PRESCRIBING.",
        "causal_validated_gate_status": caps["capabilities"]["CAUSAL_ESTIMATION_VALIDATED"]["status"],
        "target_trial_spec": spec.model_dump(mode="json"),
        "target_trial_report": p61,
        "longitudinal_msm_report": p62,
    }


@app.get("/api/v1/policy/simulator-audit")
def get_policy_simulator_and_ope_audit() -> dict[str, Any]:
    """Phase 6.5 (P6-507..P6-512): Simulator Reward Decomposition, State-Action Support & OPE Comparison."""
    p63_path = ARTIFACTS_DIR / "p6_h3_1_simulator_audit.json"
    p64_path = ARTIFACTS_DIR / "p6_h4_1_ope_evaluation.json"
    p63 = json.loads(p63_path.read_text(encoding="utf-8")) if p63_path.exists() else {}
    p64 = json.loads(p64_path.read_text(encoding="utf-8")) if p64_path.exists() else {}
    caps = evaluate_capability_gates()
    return {
        "research_only_warning": "SIMULATOR_TRAINED / SIMULATED_MECHANISTIC RESEARCH ONLY — ZERO CLINICAL TREATMENT AUTHORITY.",
        "policy_capability_status": caps["capabilities"]["POLICY_EVALUATION_VALIDATED"]["status"],
        "global_ws5_unlocked": caps["global_ws5_unlocked"],
        "simulator_reward_audit": p63,
        "ope_evaluation": p64,
    }


@app.post("/api/v1/intelligence/synthesize")
def invoke_scientific_intelligence() -> dict[str, Any]:
    try:
        gate_status = require_ws1_to_ws4_gates(action="WS5 Scientific Intelligence synthesis")
    except WorkstreamGateLockedError as exc:
        raise HTTPException(status_code=423, detail=str(exc)) from exc
    return {"status": "unlocked", "gates": gate_status}


@app.get("/api/v1/experiments")
def get_experiment_registry() -> dict[str, Any]:
    report_path = ARTIFACTS_DIR / "ablation_benchmark_report.json"
    if not report_path.exists():
        return run_full_phase2_benchmark(seed=42, hypothesis_id="BASELINE-V2.4")
    return json.loads(report_path.read_text(encoding="utf-8"))
