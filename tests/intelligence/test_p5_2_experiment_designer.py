"""ATHENA Phase 5.2 Acceptance Suite (P5-201..P5-216): Experiment Design & Registration Integrity.

Covers blueprint exit gate #3: `test_registration_integrity`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from athena_contracts import DatasetRole
from athena_intelligence.evidence_engine import build_default_evidence_engine
from athena_intelligence.experiment_designer import (
    CONSUMED_TEST_SPLITS,
    check_dataset_eligibility,
    compute_spec_config_sha256,
    design_experiment_specification,
    estimate_statistical_power,
    preregister_experiment_spec,
)
from athena_intelligence.hypothesis_engine import generate_hypothesis_from_question
from athena_registry import DatasetBoundaryViolationError, Phase4RegistrationError, verify_experiment_specification


@pytest.mark.parametrize("consumed_ds", sorted(CONSUMED_TEST_SPLITS.keys()))
def test_registration_integrity_blocks_all_consumed_test_splits(consumed_ds: str) -> None:
    """Exit Gate #3: every consumed Phase 3/4 holdout is permanently blocked from primary confirmation or tuning."""
    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Audit PI3K_AKT_mTOR pathway concordance in LUAD",
        retriever=retriever,
        ledger=ledger,
    )
    spec = design_experiment_specification(
        hyp,
        dataset_requests=[(consumed_ds, DatasetRole.UNTOUCHED_EXTERNAL_HOLDOUT.value)],
        runner_id="molecular_pathway_disagreement_audit",
    )
    assert spec.preregistration_valid is False
    assert any("CONSUMED_SPLIT_VIOLATION" in r for r in spec.blocking_reasons)
    with pytest.raises(DatasetBoundaryViolationError):
        verify_experiment_specification(spec)


def test_registration_integrity(tmp_path: Path) -> None:
    """Exit Gate #3: valid spec passes SHA-256 freeze & power; missing power, overlap, or GPU gate triggers properly."""
    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        retriever=retriever,
        ledger=ledger,
    )

    # 1. Valid specification pre-registers cleanly
    spec = design_experiment_specification(
        hyp,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        runner_id="molecular_pathway_disagreement_audit",
        seed=42,
    )
    assert spec.preregistration_valid is True
    assert len(spec.config_sha256) == 64
    assert spec.config_sha256 == compute_spec_config_sha256(spec)
    assert spec.license_verified is True
    assert spec.patient_overlap_verified is True
    assert spec.statistical_plan.missing_data_policy == "NO_SILENT_IMPUTATION_EXPLICIT_MISSINGNESS"
    assert spec.statistical_plan.achieved_power_estimate >= 0.80

    out_file = preregister_experiment_spec(spec, output_dir=tmp_path)
    assert out_file.exists()

    # 2. Missing power justification fails registration
    no_power = design_experiment_specification(
        hyp,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        power_justification_override="too short",
    )
    assert no_power.preregistration_valid is False
    with pytest.raises(Phase4RegistrationError):
        verify_experiment_specification(no_power)

    # 3. Overlapping train/eval patient IDs rejected
    overlap_elig = check_dataset_eligibility(
        "TCGA-CPTAC-LUAD-DISCOVERY",
        DatasetRole.CALIBRATION_CV.value,
        train_patient_ids={"PT-1", "PT-2", "PT-3"},
        eval_patient_ids={"PT-3", "PT-4"},
    )
    assert overlap_elig.eligible is False
    assert overlap_elig.overlapping_patient_count == 1
    assert any("PATIENT_OVERLAP_VIOLATION" in r for r in overlap_elig.rejection_reasons)

    # 4. GPU / expensive run automatically requires human approval (P5-216)
    gpu_spec = design_experiment_specification(
        hyp,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        requires_gpu=True,
        max_wall_sec=600,
    )
    assert gpu_spec.requires_human_approval is True
    assert any("COMPUTE_INTENSIVE" in r for r in gpu_spec.human_approval_reasons)

    # 5. Analytical power estimator sanity check
    pwr = estimate_statistical_power(sample_size=200, min_detectable_effect=0.05, noise_sd=0.15)
    assert 0.8 < pwr["achieved_power_estimate"] <= 1.0
