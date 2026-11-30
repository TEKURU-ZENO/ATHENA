"""ATHENA Contracts: Canonical Pydantic v2 DTOs, Provenance, and API Schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ProvenanceOrigin(str, Enum):
    """Explicitly distinguishes measured real clinical values from inferred latent parameters and simulated projections."""

    OBSERVED_EXTERNAL = "OBSERVED_EXTERNAL"
    INFERRED_NEURAL = "INFERRED_NEURAL"
    SIMULATED_MECHANISTIC = "SIMULATED_MECHANISTIC"


class ProvenanceRecord(BaseModel):
    """Cryptographic and scientific lineage attached to every patient state, feature, and experiment."""

    source_dataset: str = Field(..., description="External dataset identifier, e.g. NCI-GDC-TCGA-LUAD or NCI-GDC-CPTAC-3")
    source_entity_id: str = Field(..., description="Original external case_id or submitter_id from GDC / cBioPortal")
    origin_type: ProvenanceOrigin = ProvenanceOrigin.OBSERVED_EXTERNAL
    manifest_sha256: str = Field(..., description="SHA-256 hash of raw data manifest")
    model_version: str = Field(default="athena-v1.0.0")
    synthetic_data: bool = Field(default=False, description="Hard invariant: must be False for real external framework validation")


class ModalityAvailability(BaseModel):
    clinical_ehr: bool = True
    pathology_wsi: bool = False
    molecular_omics: bool = False
    longitudinal_followup: bool = False


class BiophysicalParameters(BaseModel):
    """Mechanistic ODE parameters θ_bio = [r_S, r_R, α, β, K, R_0] + two-compartment PK/PD."""

    r_S: float = Field(..., gt=0.0, description="Intrinsic sensitive cell proliferation rate (day^-1)")
    r_R: float = Field(..., gt=0.0, description="Intrinsic resistant cell proliferation rate (day^-1), typically r_R < r_S")
    d_S: float = Field(default=0.012, ge=0.0, description="Sensitive natural apoptosis rate (day^-1)")
    d_R: float = Field(default=0.010, ge=0.0, description="Resistant natural apoptosis rate (day^-1)")
    alpha: float = Field(..., gt=0.0, description="Competition coefficient: resistant effect on sensitive cells")
    beta: float = Field(..., gt=0.0, description="Competition coefficient: sensitive suppression of resistant cells")
    K: float = Field(..., gt=0.0, description="Anatomical carrying capacity (normalized cell volume units)")
    R0_fraction: float = Field(..., ge=0.0, le=1.0, description="Initial treatment-resistant clonal fraction R(0)/[S(0)+R(0)]")
    # Two-compartment PK/PD parameters
    V_c: float = Field(default=12.0, gt=0.0, description="Central plasma compartment volume (L)")
    V_p: float = Field(default=28.0, gt=0.0, description="Peripheral tissue compartment volume (L)")
    k_el: float = Field(default=0.35, gt=0.0, description="Central elimination rate constant (day^-1)")
    k_12: float = Field(default=0.22, gt=0.0, description="Central to peripheral transfer rate (day^-1)")
    k_21: float = Field(default=0.18, gt=0.0, description="Peripheral to central transfer rate (day^-1)")
    E_max: float = Field(default=0.085, gt=0.0, description="Maximum Hill PD drug kill rate on sensitive clone (day^-1)")
    EC_50: float = Field(default=1.25, gt=0.0, description="Half-maximal effective peripheral concentration (mg/L)")
    hill_gamma: float = Field(default=1.6, gt=0.0, description="Hill cooperativity coefficient")


class ConformalPredictionInterval(BaseModel):
    """Non-exchangeable Conformalized Quantile Regression (CQR) prediction interval."""

    alpha: float = Field(default=0.10, description="Miscoverage level, e.g. 0.10 for 90% coverage guarantee")
    lower_bound: float
    point_estimate: float
    upper_bound: float
    interval_width: float
    exceeds_safety_threshold: bool = False


class DynamicPatientState(BaseModel):
    """Formal patient state S_t = <z_anat(t), z_mol(t), z_cell(t), x_clin(t), θ_bio(t), u_t>."""

    patient_key: str
    submitter_id: str
    cohort: str
    time_days: float = 0.0
    # Macroscopic / cellular / clinical measurables
    disease_burden_volume_cm3: float
    normalized_burden: float
    sensitive_fraction: float
    resistant_fraction: float
    lymphocyte_infiltration: float
    stromal_fraction: float
    necrotic_fraction: float
    drug_conc_central: float = 0.0
    drug_conc_peripheral: float = 0.0
    cumulative_toxicity: float = 0.0
    # Clinical covariates & survival outcome from external dataset
    age_years: float
    stage: str
    vital_status: str
    observed_time_days: float
    event_occurred: bool
    # Molecular mutations & pathway scores
    driver_mutations: list[str] = Field(default_factory=list)
    pathway_activations: dict[str, float] = Field(default_factory=dict)
    # Embeddings (low-dim projections for serialization)
    z_anat: list[float] = Field(default_factory=list)
    z_cell_tme: list[float] = Field(default_factory=list)
    z_mol_pathway: list[float] = Field(default_factory=list)
    z_clin: list[float] = Field(default_factory=list)
    z_fused: list[float] = Field(default_factory=list)
    # Biophysical parameters & uncertainty
    theta_bio: BiophysicalParameters
    uncertainty_cqr: ConformalPredictionInterval
    modality_availability: ModalityAvailability
    provenance: ProvenanceRecord


class TrajectoryPoint(BaseModel):
    day: float
    total_burden: float
    sensitive_burden: float
    resistant_burden: float
    resistant_fraction: float
    c_cent: float
    c_peri: float
    dose_intensity: float
    cumulative_toxicity: float
    lower_ci_90: float
    upper_ci_90: float


class CounterfactualBranchResult(BaseModel):
    scenario_name: str
    policy_type: str
    projected_volume_change_pct: float
    emergent_resistant_fraction_pct: float
    grade3_toxicity_probability_pct: float
    expected_ttp_days: float
    ttp_std_days: float
    objective_response_prob_pct: float
    progression_prob_pct: float
    mean_policy_utility: float
    trajectory: list[TrajectoryPoint]


class AblationTierMetrics(BaseModel):
    tier_id: str
    tier_name: str
    architecture_config: str
    cohort_name: str
    n_patients_train: int
    n_patients_test: int
    survival_c_index: float
    survival_c_index_std: float
    high_risk_auroc: float
    trajectory_mae_pct: float
    cqr_empirical_coverage_90: float
    cqr_mean_interval_width: float
    policy_ttp_gain_vs_mtd: float
    policy_mean_resistance_pct: float
    brier_calibration_score: float
