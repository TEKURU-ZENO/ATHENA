"""Governance, Boundary, Manifest & WS5 Lockout Tests for Phase 3.0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from athena_api.main import get_hypothesis_registry, get_patient_state, invoke_scientific_intelligence, list_patients
from athena_contracts import DatasetBoundarySpec, DatasetRole, HypothesisSpec, HypothesisStatus, ProvenanceOrigin
from athena_experiments import run_full_phase2_benchmark
from athena_registry import (
    DatasetBoundaryViolationError,
    ManifestIntegrityError,
    UnregisteredExperimentError,
    WorkstreamGateLockedError,
    evaluate_workstream_gates,
    get_hypothesis,
    load_hypothesis_registry,
    prepare_registered_run,
    require_ws1_to_ws4_gates,
    save_run_manifest,
    verify_dataset_boundaries,
)
from athena_simulation import build_prior_identifiability_report
from athena_twin import get_prior_simulator_params
from fastapi import HTTPException


def test_six_distinct_provenance_origins_and_identifiability_contract() -> None:
    expected = {
        "OBSERVED_EXTERNAL",
        "DERIVED_FROM_OBSERVED",
        "PRIOR_HEURISTIC",
        "INFERRED_MECHANISTIC",
        "SIMULATED_MECHANISTIC",
        "SIMULATOR_TRAINED",
    }
    assert {o.value for o in ProvenanceOrigin} == expected

    params = get_prior_simulator_params({"stage_numeric": 3.0, "mut_TP53": 1.0}, v0=40.0)
    report = build_prior_identifiability_report(v0=40.0, p=params)
    assert report.origin == ProvenanceOrigin.PRIOR_HEURISTIC
    assert report.practical_identifiability.classification == "NON_IDENTIFIABLE"
    assert report.practical_identifiability.n_observations == 0
    assert all(not allowed for allowed in report.posterior_uncertainty.point_estimate_allowed.values())


def test_hypothesis_registry_loaded_and_unregistered_runs_fail() -> None:
    reg = load_hypothesis_registry()
    for hid in ("BASELINE-V2.4", "H1.1", "H1.2", "H2.1", "H2.2", "H3.1", "H3.2", "H4.1", "H4.2", "H5.1"):
        assert hid in reg
    assert reg["H2.1"].status == HypothesisStatus.BLOCKED_MISSING_LONGITUDINAL_DATA
    assert reg["H5.1"].status == HypothesisStatus.GATED_LOCKED

    with pytest.raises(UnregisteredExperimentError):
        run_full_phase2_benchmark(hypothesis_id=None, rebuild_wsi_features=False)

    with pytest.raises(UnregisteredExperimentError):
        run_full_phase2_benchmark(hypothesis_id="NONEXISTENT-99", rebuild_wsi_features=False)


def test_external_boundary_sha256_and_disjoint_adaptation_enforcement() -> None:
    spec_h31 = get_hypothesis("H3.1")
    with pytest.raises(DatasetBoundaryViolationError, match="HISTORICAL_FROZEN_REFERENCE"):
        verify_dataset_boundaries(
            spec_h31,
            tuning_datasets=["MSKCC-LUAD"],
            evaluation_datasets=["MSKCC-LUAD"],
            verify_hashes=False,
        )

    with pytest.raises(DatasetBoundaryViolationError, match="Disjoint target adaptation split violated"):
        verify_dataset_boundaries(
            spec_h31,
            tuning_datasets=["TCGA-LUAD"],
            evaluation_datasets=["ONCOSG-LUAD"],
            adaptation_patient_ids={"P-001", "P-002"},
            evaluation_patient_ids={"P-002", "P-003"},
            verify_hashes=False,
        )

    bad_hash_spec = HypothesisSpec(
        hypothesis_id="H-BAD-HASH",
        workstream="WS1",
        stage="3.1",
        title="Bad Hash Check",
        statement="Test SHA-256 verification",
        status=HypothesisStatus.REGISTERED,
        expected_provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL],
        dataset_boundaries=[
            DatasetBoundarySpec(
                dataset_id="TCGA-LUAD",
                role=DatasetRole.CALIBRATION_CV,
                manifest_source_name="NCI_GDC_TCGA_LUAD_STRICT",
                expected_sha256="0" * 64,
                allow_hyperparam_tuning=True,
                allow_evaluation=True,
            )
        ],
    )
    with pytest.raises(ManifestIntegrityError, match="SHA-256 mismatch"):
        verify_dataset_boundaries(bad_hash_spec, verify_hashes=True)


def test_runtime_ws5_lockout_and_unlock_transition(tmp_path: Path) -> None:
    gates = evaluate_workstream_gates()
    assert gates["ws5_unlocked"] is False
    assert gates["ws5_gate_status"] == "BLOCKED"

    with pytest.raises(WorkstreamGateLockedError):
        require_ws1_to_ws4_gates()

    with pytest.raises(WorkstreamGateLockedError):
        prepare_registered_run("H5.1", verify_hashes=False)

    with pytest.raises(HTTPException) as exc_info:
        invoke_scientific_intelligence()
    assert exc_info.value.status_code == 423

    # Verify WS5 unlocks strictly when all WS1-WS4 hypotheses report PASSED
    for ws, hid in (("WS1", "H1.1"), ("WS2", "H2.1"), ("WS3", "H3.1"), ("WS4", "H4.1")):
        (tmp_path / f"{hid}.yaml").write_text(
            f"hypothesis_id: {hid}\nworkstream: {ws}\nstage: '3.x'\ntitle: Pass\nstatement: Test\n"
            f"status: PASSED\nexpected_provenance_origins: [OBSERVED_EXTERNAL]\n",
            encoding="utf-8",
        )
    unlocked = require_ws1_to_ws4_gates(hypotheses_dir=tmp_path)
    assert unlocked["ws5_unlocked"] is True
    assert unlocked["ws5_gate_status"] == "PASSED"


def test_versioned_run_manifest_and_api_registry_surface(tmp_path: Path) -> None:
    spec, manifest = prepare_registered_run(
        "BASELINE-V2.4",
        seed=42,
        tuning_datasets=["TCGA-LUAD", "CPTAC-LUAD"],
        evaluation_datasets=["TCGA-LUAD", "CPTAC-LUAD", "ONCOSG-LUAD", "MSKCC-LUAD"],
        verify_hashes=True,
    )
    assert spec.hypothesis_id == "BASELINE-V2.4"
    out_file = save_run_manifest(manifest, metrics={"smoke_check": 1.0}, output_dir=tmp_path)
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["hypothesis_id"] == "BASELINE-V2.4"
    assert saved["ws5_gate_status"] == "BLOCKED"
    assert len(saved["raw_manifest_sha256"]) == 64

    reg_resp = get_hypothesis_registry()
    assert reg_resp["gates"]["ws5_unlocked"] is False
    assert len(reg_resp["provenance_origins"]) == 6
    assert reg_resp["longitudinal_feasibility_audit"]["h2_1_status"] == "BLOCKED_MISSING_LONGITUDINAL_DATA"

    p_key = list_patients(cohort=None, wsi_only=True, limit=1)["patients"][0]["patient_key"]
    state = get_patient_state(p_key)
    assert "identifiability_report" in state
    assert state["identifiability_report"]["practical_identifiability"]["classification"] == "NON_IDENTIFIABLE"
