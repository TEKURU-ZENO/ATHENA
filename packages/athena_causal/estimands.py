"""ATHENA Phase 6.0 (P6-004..P6-014): Causal Estimand & Target-Trial Specification Governance."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from athena_contracts import (
    CausalEstimand,
    CausalEstimandType,
    TargetTrialSpecification,
)
from athena_intelligence.experiment_designer import CONSUMED_TEST_SPLITS
from athena_registry import GovernanceError


class TargetTrialValidationError(GovernanceError):
    """Raised when a TargetTrialSpecification omits mandatory causal identification or design safeguards."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_trial_config_sha256(spec: TargetTrialSpecification) -> str:
    payload = spec.model_dump(mode="json")
    payload.pop("config_sha256", None)
    payload.pop("created_at_utc", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_target_trial_specification(spec: TargetTrialSpecification) -> dict[str, Any]:
    """Audit a TargetTrialSpecification before any causal estimator is permitted to run (P6-004..P6-014)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not spec.trial_id.strip() or not spec.hypothesis_id.strip():
        errors.append("Missing trial_id or hypothesis_id.")
    if not spec.eligibility_criteria:
        errors.append("Missing explicit eligibility_criteria (P6-007).")
    if not spec.time_zero_definition.strip():
        errors.append("Missing explicit time_zero_definition (P6-007).")
    if not spec.follow_up_end_rule.strip() or not spec.censoring_definition.strip():
        errors.append("Missing follow_up_end_rule or censoring_definition (P6-008).")
    if not spec.baseline_confounders:
        errors.append("At least one measured baseline confounder must be declared (P6-009).")
    if not spec.estimand.identification_assumptions:
        errors.append("Estimand must declare explicit identification_assumptions (P6-011).")
    if not spec.estimand.prohibited_interpretations:
        errors.append("Estimand must declare prohibited_interpretations (P6-012).")
    if not spec.patient_overlap_checked:
        errors.append("Dataset patient_overlap_checked must be verified True before execution (P6-013).")
    if spec.dataset_id in CONSUMED_TEST_SPLITS:
        errors.append(
            f"Consumed external split '{spec.dataset_id}' cannot be used as a primary causal target-trial dataset."
        )
    if spec.design_type == "PREVALENT_USER":
        warnings.append("PREVALENT_USER_BIAS_RISK: prevalent-user design risks depletion of susceptibles.")
    if not spec.dag_edges:
        warnings.append("NO_CAUSAL_DAG: explicit directed acyclic graph edges recommended for transparency.")

    if errors:
        raise TargetTrialValidationError(
            f"TargetTrialSpecification '{spec.trial_id}' failed P6.0 pre-execution audit: {'; '.join(errors)}"
        )

    return {
        "trial_id": spec.trial_id,
        "valid": True,
        "config_sha256": compute_trial_config_sha256(spec),
        "warnings": warnings,
    }


def build_default_luad_target_trial(
    *,
    dataset_id: str = "TCGA-CPTAC-LUAD-DISCOVERY",
    estimand_type: CausalEstimandType = CausalEstimandType.ATE,
    design_type: str = "NEW_USER_ACTIVE_COMPARATOR",
) -> TargetTrialSpecification:
    """Construct the pre-registered Phase 6 reference target trial specification (P6-014)."""
    est = CausalEstimand(
        estimand_id="EST-P6-LUAD-ADJUVANT-VS-OBS",
        estimand_type=estimand_type,
        treatment_arm="Systemic_Adjuvant_Therapy_Within_90d",
        comparator_arm="Active_Surveillance_No_Early_Systemic_Therapy",
        outcome_definition="365-day overall survival probability / RMST difference",
        horizon_days=365.0,
        target_population="Histologically confirmed LUAD patients with non-missing stage, age, sex, and observed time zero.",
    )
    spec = TargetTrialSpecification(
        trial_id="TT-P6-LUAD-001",
        hypothesis_id="P6-H1.1",
        title="Target-Trial Emulation: Early Systemic Therapy vs Surveillance in LUAD (Observational Identifiability Audit)",
        estimand=est,
        eligibility_criteria=[
            "Confirmed LUAD diagnosis in harmonized cohort",
            "Observed baseline age, sex, and AJCC stage",
            "Positive follow-up time from diagnosis/time zero (> 0 days)",
            "New-user status: no prior systemic therapy recorded before time zero",
        ],
        exclusion_criteria=[
            "Missing survival time or vital status",
            "Treatment initiation after follow-up censoring (immortal-time risk)",
        ],
        time_zero_definition="Date of initial pathologic LUAD diagnosis (t = 0 days); eligibility and baseline confounders measured at or before t = 0.",
        treatment_assignment_window_days=90.0,
        grace_period_days=30.0,
        follow_up_end_rule="Earliest of death, loss to follow-up, competing non-cancer event, or 365-day administrative horizon.",
        censoring_definition="Right-censored at last confirmed clinical follow-up without death event; IPCW weights applied.",
        competing_events=["non_cancer_mortality_or_loss_to_follow_up"],
        baseline_confounders=["age_years", "stage_numeric", "sex_male", "cohort_indicator"],
        time_varying_confounders=["disease_response_state", "cumulative_toxicity_proxy"],
        dataset_id=dataset_id,
        patient_overlap_checked=True,
        design_type=design_type,
        dag_edges=[
            ("stage_numeric", "treatment"),
            ("stage_numeric", "outcome"),
            ("age_years", "treatment"),
            ("age_years", "outcome"),
            ("sex_male", "outcome"),
            ("cohort_indicator", "treatment"),
            ("cohort_indicator", "outcome"),
            ("treatment", "outcome"),
            ("unmeasured_performance_status", "treatment"),
            ("unmeasured_performance_status", "outcome"),
        ],
        created_at_utc=_utc_now(),
    )
    return spec.model_copy(update={"config_sha256": compute_trial_config_sha256(spec)})
