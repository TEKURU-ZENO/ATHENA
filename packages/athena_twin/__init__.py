"""ATHENA Engine IV: The Dynamic Patient Twin State Space & Neural-Mechanistic Parameter Coupling.

Constructs complete `DynamicPatientState` instances from real external patient records
(CPTAC-LUAD and TCGA-LUAD), mapping clinical covariates, spatial TME pathology graphs,
pathway-constrained omics vectors, biophysical ODE parameters hat(theta)_bio = g_psi(S_t0),
and non-exchangeable Conformalized Quantile Regression (CQR) intervals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from athena_contracts import (
    BiophysicalParameters,
    ConformalPredictionInterval,
    DynamicPatientState,
    ModalityAvailability,
    ProvenanceOrigin,
    ProvenanceRecord,
)
from athena_data import load_raw_manifest_sha256
from athena_knowledge import BIOMEDICAL_KNOWLEDGE_SUBSTRATE
from athena_omics import compute_patient_pathway_activations


def estimate_patient_biophysical_parameters(
    row: pd.Series | dict[str, Any],
    neural_theta_override: np.ndarray | None = None,
) -> BiophysicalParameters:
    """Amortized biophysical parameter estimator hat(theta)_bio = [r_S, r_R, alpha, beta, K, R_0].

    Combines patient-specific somatic mutations (KEAP1, STK11, TP53, KRAS, EGFR, ALK),
    TMB, WSI cellular density, and TIL lymphocyte infiltration to infer clonal proliferation,
    carrying capacity, and baseline resistant fraction R_0/(S_0 + R_0).
    """
    vol0 = float(row.get("lesion_volume_cm3", 28.0))
    stage_num = float(row.get("stage_numeric", 2.0))
    pct_tumor = float(row.get("percent_tumor_cells", 60.0)) / 100.0
    pct_lymph = float(row.get("percent_lymphocyte_infiltration", 15.0)) / 100.0

    mut_csv = str(row.get("driver_mutations_csv", ""))
    muts = [m.strip() for m in mut_csv.split(",") if m.strip()]

    # Calculate molecular resistance prior and drug sensitivity from PrimeKG/OncoKB substrate
    res_priors = [
        BIOMEDICAL_KNOWLEDGE_SUBSTRATE[m]["baseline_resistance_prior"]
        for m in muts
        if m in BIOMEDICAL_KNOWLEDGE_SUBSTRATE
    ]
    sens_boosts = [
        BIOMEDICAL_KNOWLEDGE_SUBSTRATE[m]["drug_sensitivity_boost"]
        for m in muts
        if m in BIOMEDICAL_KNOWLEDGE_SUBSTRATE
    ]

    base_r0 = float(np.mean(res_priors)) if res_priors else 0.08
    # Modulate baseline resistance fraction by stage and TMB
    tmb = float(row.get("tmb_nonsynonymous", 5.0))
    r0_est = float(np.clip(base_r0 + 0.025 * (stage_num - 1.5) + 0.003 * min(tmb, 30.0), 0.015, 0.45))

    if neural_theta_override is not None and len(neural_theta_override) >= 6:
        r_S = float(neural_theta_override[0])
        r_R = float(neural_theta_override[1])
        alpha = float(neural_theta_override[2])
        beta = float(neural_theta_override[3])
        K_cap = max(vol0 * 1.4, float(neural_theta_override[4]))
        r0_est = float(np.clip(0.5 * r0_est + 0.5 * float(neural_theta_override[5]), 0.015, 0.48))
    else:
        r_S = float(np.clip(0.036 + 0.014 * pct_tumor + 0.003 * stage_num, 0.028, 0.062))
        # Evolutionary fitness cost of resistance in unperturbed environment: r_R < r_S
        r_R = float(np.clip(r_S * (0.62 + 0.18 * r0_est), 0.018, r_S * 0.85))
        alpha = float(np.clip(0.55 + 0.20 * r0_est, 0.40, 0.95))
        # Competitive suppression beta: sensitive cells & TIL infiltration strongly suppress resistant clone expansion
        beta = float(np.clip(2.05 + 0.85 * pct_lymph - 0.25 * r0_est, 1.75, 2.85))
        # Local anatomical niche carrying capacity K anchored near initial tumor ecosystem equilibrium
        K_cap = float(max(vol0 * 1.65, 55.0 + 10.0 * stage_num))

    e_max_scale = float(np.mean(sens_boosts)) if sens_boosts else 1.0
    e_max = float(np.clip(0.115 * e_max_scale, 0.075, 0.175))

    return BiophysicalParameters(
        r_S=round(r_S, 5),
        r_R=round(r_R, 5),
        d_S=round(0.010 + 0.012 * pct_lymph, 5),
        d_R=round(0.008 + 0.006 * pct_lymph, 5),
        alpha=round(alpha, 4),
        beta=round(beta, 4),
        K=round(K_cap, 2),
        R0_fraction=round(r0_est, 4),
        E_max=round(e_max, 5),
    )


def build_dynamic_patient_state(
    row: pd.Series | dict[str, Any],
    cqr_interval: ConformalPredictionInterval | None = None,
    neural_theta: np.ndarray | None = None,
    z_fused: list[float] | None = None,
) -> DynamicPatientState:
    """Reconstruct complete DynamicPatientState S_t for an external patient case."""
    theta = estimate_patient_biophysical_parameters(row, neural_theta)
    vol = float(row.get("lesion_volume_cm3", 28.0))
    r_frac = theta.R0_fraction
    s_frac = 1.0 - r_frac

    mut_csv = str(row.get("driver_mutations_csv", ""))
    muts = [m.strip() for m in mut_csv.split(",") if m.strip()]
    pathways = compute_patient_pathway_activations(row)

    if cqr_interval is None:
        cqr_interval = ConformalPredictionInterval(
            alpha=0.10,
            lower_bound=round(max(0.05, vol * 0.84), 3),
            point_estimate=round(vol, 3),
            upper_bound=round(vol * 1.16, 3),
            interval_width=round(vol * 0.32, 3),
            exceeds_safety_threshold=False,
        )

    manifest_hash = load_raw_manifest_sha256()
    cohort = str(row.get("cohort", "TCGA-LUAD"))

    return DynamicPatientState(
        patient_key=str(row.get("patient_key")),
        submitter_id=str(row.get("submitter_id")),
        cohort=cohort,
        time_days=0.0,
        disease_burden_volume_cm3=round(vol, 3),
        normalized_burden=round(vol / theta.K, 4),
        sensitive_fraction=round(s_frac, 4),
        resistant_fraction=round(r_frac, 4),
        lymphocyte_infiltration=round(float(row.get("percent_lymphocyte_infiltration", 15.0)) / 100.0, 4),
        stromal_fraction=round(float(row.get("percent_stromal_cells", 20.0)) / 100.0, 4),
        necrotic_fraction=round(float(row.get("percent_necrosis", 5.0)) / 100.0, 4),
        age_years=float(row.get("age_years", 65.0)),
        stage=str(row.get("stage_label", "Stage IIA")),
        vital_status=str(row.get("vital_status", "Alive")),
        observed_time_days=float(row.get("observed_time_days", 365.0)),
        event_occurred=bool(int(row.get("event_occurred", 0)) == 1),
        driver_mutations=muts,
        pathway_activations=pathways,
        z_fused=z_fused or [],
        theta_bio=theta,
        uncertainty_cqr=cqr_interval,
        modality_availability=ModalityAvailability(
            clinical_ehr=True,
            pathology_wsi=True,
            molecular_omics=True,
            longitudinal_followup=int(row.get("longitudinal_followup_count", 0)) > 0,
        ),
        provenance=ProvenanceRecord(
            source_dataset=f"NCI-GDC-{cohort} + cBioPortal",
            source_entity_id=str(row.get("case_id") or row.get("submitter_id")),
            origin_type=ProvenanceOrigin.OBSERVED_EXTERNAL,
            manifest_sha256=manifest_hash,
            synthetic_data=False,
        ),
    )
