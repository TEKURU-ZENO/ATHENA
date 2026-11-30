"""ATHENA Engine IV (Phase 2): Patient Record Assembly & Prior-Heuristic Simulator Twin Setup.

Strictly separates:
1. Observed external patient attributes (`PatientRecord`, `None` when missing in external sources).
2. Derived real-pixel WSI morphology & Delaunay graph features (`DERIVED_FROM_OBSERVED`).
3. Prior-heuristic simulator parameters (`heuristic_patient_params`, `PRIOR_HEURISTIC`) — explicitly
   marked as hand-specified priors, not fitted to longitudinal patient trajectories.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from athena_contracts import (
    BiophysicalParameters,
    ModalityAvailability,
    PatientRecord,
    ProvenanceOrigin,
    ProvenanceRecord,
)
from athena_data import load_raw_manifest_sha256
from athena_simulation import heuristic_patient_params
from athena_vision import PATHOLOGY_FEATURES


def _opt_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _opt_str(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    return s if s and s.lower() != "nan" else None


def build_patient_record(row: pd.Series | dict[str, Any]) -> PatientRecord:
    """Build a strictly provenance-tracked `PatientRecord` from a harmonized cohort row."""
    cohort = str(row.get("cohort", "TCGA-LUAD"))
    sub_id = str(row.get("submitter_id", ""))
    omics_prof = int(row.get("omics_profiled", 0)) == 1
    has_wsi = int(row.get("has_wsi_features", 0)) == 1

    muts: list[str] | None = None
    if omics_prof:
        raw_m = _opt_str(row.get("driver_mutations_csv"))
        muts = [m.strip() for m in raw_m.split(",") if m.strip()] if raw_m else []

    path_feats: dict[str, float] | None = None
    n_tiles = 0
    if has_wsi:
        path_feats = {}
        for col in PATHOLOGY_FEATURES:
            val = _opt_float(row.get(f"wsi_{col}"))
            if val is not None:
                path_feats[col] = round(val, 4)
        n_tiles_val = _opt_float(row.get("wsi_n_tiles"))
        n_tiles = int(n_tiles_val) if n_tiles_val is not None else 0

    return PatientRecord(
        patient_key=str(row.get("patient_key", f"{cohort}:{sub_id}")),
        submitter_id=sub_id,
        cohort=cohort,
        age_years=_opt_float(row.get("age_years")),
        sex=_opt_str(row.get("sex")),
        stage_numeric=_opt_float(row.get("stage_numeric")),
        stage_label=_opt_str(row.get("stage_label")),
        pack_years=_opt_float(row.get("pack_years")),
        os_time_days=float(row.get("os_time_days")),
        os_event=bool(int(row.get("os_event", 0)) == 1),
        survival_source=str(row.get("survival_source", "unknown")),
        driver_mutations=muts,
        pathology_features=path_feats,
        modality_availability=ModalityAvailability(
            clinical=True,
            survival=True,
            omics_profiled=omics_prof,
            wsi_fullres_tiles=n_tiles,
        ),
        provenance=ProvenanceRecord(
            source_dataset=f"NCI-GDC-{cohort} + cBioPortal",
            source_entity_id=str(row.get("case_id") or sub_id),
            origin_type=ProvenanceOrigin.OBSERVED_EXTERNAL,
            manifest_sha256=load_raw_manifest_sha256(),
            note="Real external patient observations; missing fields preserved as null.",
        ),
    )


def get_prior_simulator_params(row: pd.Series | dict[str, Any], v0: float = 40.0) -> BiophysicalParameters:
    """Return hand-specified PRIOR_HEURISTIC Lotka-Volterra + PK/PD center for exploratory simulation."""
    return heuristic_patient_params(dict(row), v0=v0)
