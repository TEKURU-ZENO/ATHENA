"""Phase 4.0 Governance Tests (P4-001 to P4-004).

Verifies:
1. P4-001: Phase 3 baseline statuses, H1.4 prerequisite block, global WS5 lockout, and capability matrix.
2. P4-002: Phase 4 governance docs and mandatory pre-registration power/precision/protocol/failure fields.
3. P4-003: Capability-specific evidence gates, anti-spoofing downgrade, and /api/v1/capabilities surface.
4. P4-004: Consumed Phase 3 test splits (PANNUKE-FOLD3, ONCOSG-LUAD, MSKCC-LUAD) locked against reuse.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from athena_api.main import get_capability_gates
from athena_contracts import (
    CapabilityGateStatus,
    DatasetBoundarySpec,
    DatasetRole,
    FailureClass,
    HypothesisSpec,
    HypothesisStatus,
    ProvenanceOrigin,
)
from athena_registry import (
    CONSUMED_PHASE3_REFERENCE_DATASETS,
    CapabilityGateLockedError,
    DatasetBoundaryViolationError,
    Phase4RegistrationError,
    PrerequisiteNotSatisfiedError,
    evaluate_capability_gates,
    evaluate_workstream_gates,
    get_hypothesis,
    load_capability_registry,
    prepare_registered_run,
    require_capability,
    verify_dataset_boundaries,
    verify_phase4_preregistration,
    verify_prerequisites,
)

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
ARTIFACTS = ROOT / "artifacts"


def test_p4_001_phase3_baseline_and_capability_matrix_preserved() -> None:
    """Phase 4.0 must never rewrite Phase 3 outcomes, unlock WS5, or bypass H1.4's prerequisite."""
    expected_statuses = {
        "BASELINE-V2.4": HypothesisStatus.PASSED,
        "H1.1": HypothesisStatus.FAILED,
        "H1.2": HypothesisStatus.FAILED,
        "H1.3": HypothesisStatus.FAILED,
        "H1.4": HypothesisStatus.REGISTERED,
        "H2.1": HypothesisStatus.BLOCKED_MISSING_LONGITUDINAL_DATA,
        "H2.2": HypothesisStatus.PASSED,
        "H2.3": HypothesisStatus.PASSED,
        "H3.1": HypothesisStatus.FAILED,
        "H3.2": HypothesisStatus.REGISTERED,
        "H3.3": HypothesisStatus.FAILED,
        "H4.1": HypothesisStatus.PASSED,
        "H4.2": HypothesisStatus.PASSED,
        "H4.3": HypothesisStatus.FAILED,
        "H5.1": HypothesisStatus.GATED_LOCKED,
    }
    for hid, expected in expected_statuses.items():
        assert get_hypothesis(hid).status == expected, f"{hid} status drifted from Phase 3 closeout"

    with pytest.raises(PrerequisiteNotSatisfiedError, match="H1.3"):
        verify_prerequisites(get_hypothesis("H1.4"))

    ws_gates = evaluate_workstream_gates()
    assert ws_gates["ws5_unlocked"] is False
    assert ws_gates["workstreams"]["WS2"]["status"] == "PASSED"
    assert ws_gates["workstreams"]["WS1"]["status"] == "FAILED"
    assert ws_gates["workstreams"]["WS3"]["status"] == "FAILED"
    assert ws_gates["workstreams"]["WS4"]["status"] == "FAILED"

    matrix_path = ARTIFACTS / "phase3_capability_matrix.json"
    assert matrix_path.exists()
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    assert matrix["baseline_release_tag"] == "v3.0-phase3-closeout"
    assert matrix["global_ws5_unlocked"] is False
    assert matrix["active_capabilities"] == ["LONGITUDINAL_STATE_FORECAST_VALIDATED"]
    assert len(matrix["immutable_provenance_origins"]) == 6


def test_p4_002_phase4_documentation_suite_and_preregistration_guards() -> None:
    """All required Phase 4.0 docs exist and Phase 4+ hypotheses must declare power/protocol/failure."""
    required_docs = (
        "PHASE4_MASTER_BLUEPRINT.md",
        "PHASE4_RESEARCH_CHARTER.md",
        "PHASE4_ARCHITECTURE.md",
        "PHASE4_DATA_STRATEGY.md",
        "PHASE4_VALIDATION_POLICY.md",
        "PHASE4_EXIT_CRITERIA.md",
    )
    for name in required_docs:
        p = DOCS / name
        assert p.exists() and p.stat().st_size > 200, f"Missing or empty Phase 4 doc: {name}"

    assert (ROOT / ".github" / "workflows" / "ci.yml").exists()

    # Incomplete Phase 4 hypothesis must be rejected before running.
    incomplete = HypothesisSpec(
        hypothesis_id="P4-H1.1",
        workstream="WS-BIO",
        stage="4.1",
        programme_phase=4,
        title="Incomplete Phase 4 test",
        statement="Missing power, protocol, and failure interpretation.",
        status=HypothesisStatus.REGISTERED,
        expected_provenance_origins=[ProvenanceOrigin.DERIVED_FROM_OBSERVED],
    )
    with pytest.raises(Phase4RegistrationError) as exc:
        verify_phase4_preregistration(incomplete)
    msg = str(exc.value)
    assert "uses_new_dataset" in msg
    assert "power_or_precision_justification" in msg
    assert "locked_evaluation_protocol" in msg
    assert "failure_interpretation" in msg

    # Complete Phase 4 hypothesis passes pre-registration validation.
    complete = incomplete.model_copy(
        update={
            "uses_new_dataset": True,
            "power_or_precision_justification": "N >= 60 independent slides gives 95% bootstrap CI width <= 0.03 on mPQ.",
            "locked_evaluation_protocol": "Single read on SHA-256 locked untouched external benchmark after checkpoint freeze.",
            "failure_interpretation": "If delta mPQ <= 0.03, PATHOLOGY_PHENOTYPING_VALIDATED stays LOCKED_SCIENTIFIC_FAILURE.",
        }
    )
    verify_phase4_preregistration(complete)


def test_p4_003_capability_gates_and_api_surface() -> None:
    """Nine capability gates separate scientific failure from data unavailability while keeping WS5 locked."""
    cap_reg = load_capability_registry()
    expected_caps = {
        "CAUSAL_ESTIMATION_RESEARCH_READY",
        "LONGITUDINAL_STATE_FORECAST_VALIDATED",
        "PATHOLOGY_PHENOTYPING_VALIDATED",
        "SPATIAL_REPRESENTATION_VALIDATED",
        "MECHANISTIC_INFERENCE_VALIDATED",
        "SURVIVAL_TRANSPORT_VALIDATED",
        "CAUSAL_ESTIMATION_VALIDATED",
        "POLICY_EVALUATION_VALIDATED",
        "RESEARCH_ASSISTANT_RESTRICTED",
        "SCIENTIFIC_AUTONOMY_ENABLED",
    }
    assert set(cap_reg.keys()) == expected_caps

    report = evaluate_capability_gates()
    assert report["global_ws5_unlocked"] is False
    assert report["active_capabilities"] == [
        "CAUSAL_ESTIMATION_RESEARCH_READY",
        "LONGITUDINAL_STATE_FORECAST_VALIDATED",
        "RESEARCH_ASSISTANT_RESTRICTED",
        "SURVIVAL_TRANSPORT_VALIDATED",
    ]

    caps = report["capabilities"]
    # H2.3 categorical transition capability is active, with kinetic overclaims explicitly prohibited.
    long_cap = require_capability("LONGITUDINAL_STATE_FORECAST_VALIDATED", action="Categorical forecast")
    assert long_cap["active"] is True
    assert long_cap["status"] == CapabilityGateStatus.ACTIVE.value
    assert any("kinetics" in c.lower() for c in long_cap["prohibited_claims"])

    # P4-H3.2 shrunk survival transport capability is active under strict disjoint S_cal scope.
    trans_cap = require_capability("SURVIVAL_TRANSPORT_VALIDATED", action="Protocol A-Shrunk external transport")
    assert trans_cap["active"] is True
    assert trans_cap["status"] == CapabilityGateStatus.ACTIVE.value

    # Scientific failures vs data unavailability vs partial refusal vs global lockout remain distinct.
    assert caps["PATHOLOGY_PHENOTYPING_VALIDATED"]["status"] == CapabilityGateStatus.LOCKED_SCIENTIFIC_FAILURE.value
    assert caps["PATHOLOGY_PHENOTYPING_VALIDATED"]["failure_class"] == FailureClass.SCIENTIFIC_FAILURE.value
    assert caps["MECHANISTIC_INFERENCE_VALIDATED"]["status"] == CapabilityGateStatus.UNAVAILABLE_MISSING_DATA.value
    assert caps["MECHANISTIC_INFERENCE_VALIDATED"]["failure_class"] == FailureClass.DATA_UNAVAILABILITY.value
    assert caps["CAUSAL_ESTIMATION_VALIDATED"]["status"] == CapabilityGateStatus.PARTIAL_REFUSAL_ONLY.value
    assert caps["CAUSAL_ESTIMATION_VALIDATED"]["failure_class"] == FailureClass.PARTIAL_SCOPE_ONLY.value
    assert caps["SCIENTIFIC_AUTONOMY_ENABLED"]["status"] == CapabilityGateStatus.LOCKED_GLOBAL_WS5.value
    assert caps["SCIENTIFIC_AUTONOMY_ENABLED"]["failure_class"] == FailureClass.GLOBAL_LOCKOUT.value

    for locked_id in (
        "PATHOLOGY_PHENOTYPING_VALIDATED",
        "SPATIAL_REPRESENTATION_VALIDATED",
        "MECHANISTIC_INFERENCE_VALIDATED",
        "POLICY_EVALUATION_VALIDATED",
        "SCIENTIFIC_AUTONOMY_ENABLED",
    ):
        with pytest.raises(CapabilityGateLockedError):
            require_capability(locked_id)

    api_resp = get_capability_gates()
    assert api_resp["active_capabilities"] == [
        "CAUSAL_ESTIMATION_RESEARCH_READY",
        "LONGITUDINAL_STATE_FORECAST_VALIDATED",
        "RESEARCH_ASSISTANT_RESTRICTED",
        "SURVIVAL_TRANSPORT_VALIDATED",
    ]
    assert api_resp["global_ws5_unlocked"] is False
    assert len(api_resp["provenance_origins"]) == 6


def test_p4_003_capability_gate_anti_spoofing_refuses_unproven_active_declaration(tmp_path: Path) -> None:
    """Declaring ACTIVE in a capability YAML cannot activate a gate whose hypotheses failed or artifacts are missing."""
    spoof_path = tmp_path / "PATHOLOGY_PHENOTYPING_VALIDATED.yaml"
    spoof_path.write_text(
        yaml.safe_dump(
            {
                "capability_id": "PATHOLOGY_PHENOTYPING_VALIDATED",
                "title": "Spoofed Pathology Gate",
                "workstream": "WS-BIO",
                "declared_status": "ACTIVE",
                "failure_class": "NONE",
                "required_hypotheses": ["H1.3"],  # H1.3 is FAILED in configs/hypotheses
                "evidence_artifacts": ["artifacts/h1_3_report.json"],
            }
        ),
        encoding="utf-8",
    )
    missing_art_path = tmp_path / "LONGITUDINAL_STATE_FORECAST_VALIDATED.yaml"
    missing_art_path.write_text(
        yaml.safe_dump(
            {
                "capability_id": "LONGITUDINAL_STATE_FORECAST_VALIDATED",
                "title": "Missing Artifact Gate",
                "workstream": "WS-LONG",
                "declared_status": "ACTIVE",
                "failure_class": "NONE",
                "required_hypotheses": ["H2.3"],  # H2.3 is PASSED, but artifact does not exist
                "evidence_artifacts": ["artifacts/does_not_exist.json"],
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_capability_gates(capabilities_dir=tmp_path)
    p_cap = report["capabilities"]["PATHOLOGY_PHENOTYPING_VALIDATED"]
    assert p_cap["active"] is False
    assert p_cap["status"] == CapabilityGateStatus.LOCKED_SCIENTIFIC_FAILURE.value
    assert "refused activation" in p_cap["reason"]

    l_cap = report["capabilities"]["LONGITUDINAL_STATE_FORECAST_VALIDATED"]
    assert l_cap["active"] is False
    assert "missing evidence artifacts" in l_cap["reason"]


@pytest.mark.parametrize("consumed_ds", sorted(CONSUMED_PHASE3_REFERENCE_DATASETS.keys()))
@pytest.mark.parametrize("bad_role", [DatasetRole.UNTOUCHED_EXTERNAL_HOLDOUT, DatasetRole.BENCHMARK_TEST])
def test_p4_004_consumed_phase3_splits_blocked_as_untouched_or_test_in_phase4(
    consumed_ds: str,
    bad_role: DatasetRole,
) -> None:
    """PANNUKE-FOLD3, ONCOSG-LUAD, and MSKCC-LUAD cannot be reused as untouched Phase 4 test sets."""
    spec = HypothesisSpec(
        hypothesis_id="P4-H9.9",
        workstream="WS-VALID",
        stage="4.1",
        programme_phase=4,
        title="Illegal Reuse of Consumed Phase 3 Split",
        statement="Attempts to treat a consumed Phase 3 cohort as untouched.",
        status=HypothesisStatus.REGISTERED,
        expected_provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL],
        uses_new_dataset=False,
        power_or_precision_justification="Sufficient events justified for test purposes only.",
        locked_evaluation_protocol="Single locked test read protocol for boundary test.",
        failure_interpretation="Failure keeps capability gate locked as scientific failure.",
        dataset_boundaries=[
            DatasetBoundarySpec(
                dataset_id=consumed_ds,
                role=bad_role,
                allow_hyperparam_tuning=False,
                allow_evaluation=True,
            )
        ],
    )
    with pytest.raises(DatasetBoundaryViolationError, match="Consumed-split lock violation"):
        verify_dataset_boundaries(spec, evaluation_datasets=[consumed_ds], verify_hashes=False)


def test_p4_004_consumed_phase3_split_allowed_only_as_frozen_reference(tmp_path: Path) -> None:
    """Phase 4 hypotheses may reference consumed cohorts strictly as read-only HISTORICAL_FROZEN_REFERENCE."""
    hyp_path = tmp_path / "P4-H1.1.yaml"
    hyp_path.write_text(
        yaml.safe_dump(
            {
                "hypothesis_id": "P4-H1.1",
                "workstream": "WS-BIO",
                "stage": "4.1",
                "programme_phase": 4,
                "title": "Regression-Tracked Architecture on New Benchmark",
                "statement": "Validates on untouched benchmark while logging Fold3 as historical reference.",
                "status": "REGISTERED",
                "expected_provenance_origins": ["DERIVED_FROM_OBSERVED"],
                "uses_new_dataset": True,
                "consumed_splits_acknowledged": ["PANNUKE-FOLD3"],
                "power_or_precision_justification": "N >= 60 external slides yields 95% bootstrap CI width <= 0.03.",
                "locked_evaluation_protocol": "Freeze checkpoint on validation; single read on untouched holdout.",
                "failure_interpretation": "If delta mPQ <= 0.03, PATHOLOGY_PHENOTYPING_VALIDATED stays locked.",
                "dataset_boundaries": [
                    {
                        "dataset_id": "PANNUKE-FOLD3",
                        "role": "HISTORICAL_FROZEN_REFERENCE",
                        "allow_hyperparam_tuning": False,
                        "allow_evaluation": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    spec, manifest = prepare_registered_run(
        "P4-H1.1",
        evaluation_datasets=["PANNUKE-FOLD3"],
        verify_hashes=False,
        hypotheses_dir=tmp_path,
    )
    assert spec.hypothesis_id == "P4-H1.1"
    assert manifest.dataset_boundaries_verified == ["PANNUKE-FOLD3:HISTORICAL_FROZEN_REFERENCE"]
