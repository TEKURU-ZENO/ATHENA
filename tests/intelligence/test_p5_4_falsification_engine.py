"""ATHENA Phase 5.4 Acceptance Suite (P5-401..P5-415): Execution & Falsification Integrity.

Covers blueprint exit gates #4 (`test_execution_integrity`) and #5 (`test_falsification_integrity`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from athena_contracts import DatasetRole, FalsificationCriterion
from athena_intelligence.evidence_engine import build_default_evidence_engine
from athena_intelligence.experiment_designer import compute_spec_config_sha256, design_experiment_specification
from athena_intelligence.falsification_engine import (
    HumanApprovalRequiredError,
    ProtocolTamperingError,
    execute_and_falsify,
)
from athena_intelligence.hypothesis_engine import generate_hypothesis_from_question


def test_execution_integrity(tmp_path: Path) -> None:
    """Exit Gate #4: executed run emits AgentExecutionReceipt with code SHA, dataset SHA-256s, config SHA, seed, and deps."""
    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        retriever=retriever,
        ledger=ledger,
    )
    spec = design_experiment_specification(
        hyp,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        runner_id="molecular_pathway_disagreement_audit",
        seed=42,
    )
    receipt, report = execute_and_falsify(spec, session_id="TEST-EXEC", output_dir=tmp_path)
    assert receipt.status == "COMPLETED"
    assert len(receipt.config_sha256) == 64
    assert receipt.config_sha256 == spec.config_sha256
    assert receipt.seed == 42
    assert "CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV" in receipt.dataset_sha256s
    assert len(receipt.dataset_sha256s["CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV"]) == 64
    assert "python" in receipt.dependency_fingerprint
    assert "numpy" in receipt.dependency_fingerprint
    assert len(receipt.input_sha256) == 64
    assert len(receipt.output_sha256) == 64
    assert report.scientific_review_required is True
    assert report.scientific_review_status == "PENDING_HUMAN_REVIEW"
    bundle_file = Path(report.reproducibility_bundle_path)
    if not bundle_file.is_absolute():
        bundle_file = Path(__file__).resolve().parents[2] / bundle_file
    assert bundle_file.exists()
    bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
    assert bundle["receipt"]["receipt_id"] == receipt.receipt_id


def test_falsification_integrity(tmp_path: Path) -> None:
    """Exit Gate #5: failing thresholds -> FAILED, protocol deviations -> confirmatory_valid=False, post-hoc edits blocked."""
    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Test whether omics improves LUAD survival C-index over clinical baseline",
        retriever=retriever,
        ledger=ledger,
    )

    # 1. Real negative survival result must automatically classify FAILED and preserve negative result
    surv_spec = design_experiment_specification(
        hyp,
        dataset_requests=[("TCGA-CPTAC-LUAD-DISCOVERY", DatasetRole.CALIBRATION_CV.value)],
        runner_id="survival_clinical_vs_omics_bootstrap",
        seed=42,
    )
    _, surv_report = execute_and_falsify(surv_spec, session_id="TEST-REAL-FAIL", output_dir=tmp_path)
    assert surv_report.verdict == "FAILED"
    assert surv_report.confirmatory_valid is True
    assert surv_report.negative_result_preserved is True
    assert len(surv_report.unexpected_exploratory_findings) >= 1

    # 2. Synthetic failing probe -> FAILED
    synth_spec = design_experiment_specification(
        hyp,
        dataset_requests=[("TCGA-CPTAC-LUAD-DISCOVERY", DatasetRole.CALIBRATION_CV.value)],
        runner_id="synthetic_falsification_probe",
        seed=42,
    )
    _, synth_rep = execute_and_falsify(synth_spec, session_id="TEST-SYNTH-FAIL", output_dir=tmp_path)
    assert synth_rep.verdict == "FAILED"

    # 3. Runtime seed deviation invalidates confirmatory status -> INCONCLUSIVE & confirmatory_valid=False
    _, dev_rep = execute_and_falsify(synth_spec, session_id="TEST-SEED-DEV", runtime_seed=999, output_dir=tmp_path)
    assert dev_rep.confirmatory_valid is False
    assert dev_rep.verdict == "INCONCLUSIVE"
    assert any(d.deviation_id == "DEV-SEED-MISMATCH" for d in dev_rep.protocol_deviations)

    # 4. Post-hoc threshold loosening after hash freeze is BLOCKED with ProtocolTamperingError
    tampered = synth_spec.model_copy(
        update={
            "falsification_criteria": [
                FalsificationCriterion(
                    criterion_id="CRIT-TAMPER",
                    metric_name="paired_delta_c_index",
                    comparator="ge",
                    threshold=-0.50,  # loosened threshold without recomputing frozen hash
                )
            ]
        }
    )
    assert tampered.config_sha256 != compute_spec_config_sha256(tampered)
    with pytest.raises(ProtocolTamperingError):
        execute_and_falsify(tampered, session_id="TEST-TAMPER", output_dir=tmp_path)

    # 5. Human-approval-required spec cannot run without recorded APPROVED decision
    gpu_spec = design_experiment_specification(
        hyp,
        dataset_requests=[("TCGA-CPTAC-LUAD-DISCOVERY", DatasetRole.CALIBRATION_CV.value)],
        runner_id="synthetic_falsification_probe",
        requires_gpu=True,
    )
    with pytest.raises(HumanApprovalRequiredError):
        execute_and_falsify(gpu_spec, session_id="TEST-NO-APPROVAL", output_dir=tmp_path)
