"""ATHENA Contracts (Phase 2): DTOs with explicit provenance and missingness.

Every value exposed by ATHENA carries one of four origins:
- OBSERVED_EXTERNAL      : copied from an external source record (GDC / cBioPortal) without modification
- DERIVED_FROM_OBSERVED  : deterministically computed from observed data (e.g. nuclei features from real WSI pixels)
- PRIOR_HEURISTIC        : hand-specified prior (e.g. biophysical ODE parameters); NOT fitted to patient data
- SIMULATED_MECHANISTIC  : output of the ODE simulator
Missing values stay `None`; nothing is imputed at the contract level.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ProvenanceOrigin(str, Enum):
    OBSERVED_EXTERNAL = "OBSERVED_EXTERNAL"
    DERIVED_FROM_OBSERVED = "DERIVED_FROM_OBSERVED"
    PRIOR_HEURISTIC = "PRIOR_HEURISTIC"
    SIMULATED_MECHANISTIC = "SIMULATED_MECHANISTIC"


class ProvenanceRecord(BaseModel):
    source_dataset: str
    source_entity_id: str
    origin_type: ProvenanceOrigin
    manifest_sha256: str
    note: str = ""


class ModalityAvailability(BaseModel):
    clinical: bool
    survival: bool
    omics_profiled: bool
    wsi_fullres_tiles: int = 0


class BiophysicalParameters(BaseModel):
    """Lotka-Volterra + 2-compartment PK/PD parameters.

    These are PRIOR_HEURISTIC values: they are not identifiable from the data ATHENA currently has
    (no longitudinal tumour-burden measurements). See `athena_simulation.local_identifiability`.
    """

    r_S: float = Field(..., gt=0.0)
    r_R: float = Field(..., gt=0.0)
    d_S: float = Field(default=0.012, ge=0.0)
    d_R: float = Field(default=0.010, ge=0.0)
    alpha: float = Field(..., gt=0.0)
    beta: float = Field(..., gt=0.0)
    K: float = Field(..., gt=0.0)
    R0_fraction: float = Field(..., ge=0.0, le=1.0)
    V_c: float = Field(default=12.0, gt=0.0)
    V_p: float = Field(default=28.0, gt=0.0)
    k_el: float = Field(default=0.35, gt=0.0)
    k_12: float = Field(default=0.22, gt=0.0)
    k_21: float = Field(default=0.18, gt=0.0)
    E_max: float = Field(default=0.085, gt=0.0)
    EC_50: float = Field(default=1.25, gt=0.0)
    hill_gamma: float = Field(default=1.6, gt=0.0)


class PatientRecord(BaseModel):
    """Observed patient-level data. `None` means missing in every source."""

    patient_key: str
    submitter_id: str
    cohort: str
    age_years: float | None
    sex: str | None
    stage_numeric: float | None
    stage_label: str | None
    pack_years: float | None
    os_time_days: float
    os_event: bool
    survival_source: str
    driver_mutations: list[str] | None  # None = not profiled
    pathology_features: dict[str, float] | None  # None = no full-res WSI tiles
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
    # Monte Carlo prior-predictive band (5th/95th percentile over parameter draws). NOT a calibrated interval.
    mc_p05: float | None = None
    mc_p95: float | None = None


class CounterfactualBranchResult(BaseModel):
    scenario_name: str
    policy_type: str
    origin: ProvenanceOrigin = ProvenanceOrigin.SIMULATED_MECHANISTIC
    horizon_days: int
    final_burden_change_pct: float
    final_resistant_fraction_pct: float
    prob_progressed_within_horizon: float
    restricted_mean_ttp_days: float  # mean of min(TTP, horizon); progression-free runs are censored at horizon
    prob_peak_toxicity_above_threshold: float
    mean_return: float
    trajectory: list[TrajectoryPoint]


class SurvivalModelResult(BaseModel):
    tier_id: str
    tier_name: str
    population: str
    n_patients: int
    n_events: int
    c_index_mean: float
    c_index_sd: float
    c_index_pooled_oof: float
    c_index_pooled_ci95: tuple[float, float]
    uno_c_index: float | None = None
    uno_c_index_ci95: tuple[float, float] | None = None
    integrated_brier_score: float | None = None
    integrated_brier_km_null: float | None = None
    iauc: float | None = None
    iauc_ci95: tuple[float, float] | None = None
    time_dependent_auc: dict[str, float] | None = None
    time_dependent_auc_ci95: dict[str, tuple[float, float]] | None = None
    notes: str = ""


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    return obj
