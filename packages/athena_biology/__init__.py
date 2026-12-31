"""ATHENA Biology (Phase 4.1 / P4-101): Shared Biological Ontology & Measurement Semantics.

Centralizes:
- Canonical nuclear phenotype ontology and cross-dataset mappings (PanNuke <-> MoNuSAC).
- Standardized tissue compartment enum (`Tumour`, `Stroma`, `Immune`, `Necrosis`, `Unassigned`).
- Physical-vs-pixel measurement unit guards (`PIXEL_SPACE_ONLY` vs `MICRON_CALIBRATED`) so
  uncalibrated pixel distances can never be silently emitted as micrometers.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class UnitCalibrationError(ValueError):
    """Raised when physical micrometer units are requested without verified positive MPP."""


class MeasurementUnitSpace(str, Enum):
    PIXEL_SPACE_ONLY = "PIXEL_SPACE_ONLY"
    MICRON_CALIBRATED = "MICRON_CALIBRATED"


class TissueCompartment(str, Enum):
    TUMOUR = "Tumour"
    STROMA = "Stroma"
    IMMUNE = "Immune"
    NECROSIS = "Necrosis"
    UNASSIGNED = "Unassigned"


CANONICAL_NUCLEAR_CLASSES: tuple[str, ...] = (
    "Neoplastic",
    "Inflammatory",
    "Connective",
    "Dead",
    "Epithelial",
)

# Harmonized biological mapping between PanNuke (5-class) and MoNuSAC (4-class: Epithelial,
# Lymphocyte, Macrophage, Neutrophil) into coarse biological super-classes for cross-benchmark evaluation.
# Both benchmarks preserve their native class labels; mapping is used strictly when evaluating a
# PanNuke-trained model zero-shot on untouched MoNuSAC annotations.
PANNUKE_TO_COARSE_BIOLOGY: dict[str, str] = {
    "Neoplastic": "Epithelial_Tumour",
    "Epithelial": "Epithelial_Tumour",
    "Inflammatory": "Immune_Leukocyte",
    "Connective": "Stromal_Connective",
    "Dead": "Dead_Necrotic",
}

MONUSAC_NATIVE_CLASSES: tuple[str, ...] = (
    "Epithelial",
    "Lymphocyte",
    "Macrophage",
    "Neutrophil",
)

MONUSAC_TO_COARSE_BIOLOGY: dict[str, str] = {
    "Epithelial": "Epithelial_Tumour",
    "Lymphocyte": "Immune_Leukocyte",
    "Macrophage": "Immune_Leukocyte",
    "Neutrophil": "Immune_Leukocyte",
}

PHENOTYPE_DEFAULT_COMPARTMENT: dict[str, TissueCompartment] = {
    "Neoplastic": TissueCompartment.TUMOUR,
    "Epithelial": TissueCompartment.TUMOUR,
    "Inflammatory": TissueCompartment.IMMUNE,
    "Connective": TissueCompartment.STROMA,
    "Dead": TissueCompartment.NECROSIS,
}


def pixels_to_microns(
    pixel_distance: float,
    *,
    mpp: float | None,
    downsample: float = 1.0,
) -> tuple[float, MeasurementUnitSpace]:
    """Convert pixel distance to micrometers ONLY when verified positive MPP is present."""
    if mpp is None or float(mpp) <= 0.0:
        raise UnitCalibrationError(
            "Physical micrometer conversion refused: microns-per-pixel (MPP) is unverified or <= 0. "
            "Report measurements explicitly in PIXEL_SPACE_ONLY."
        )
    if float(downsample) <= 0.0:
        raise UnitCalibrationError(f"Invalid downsample factor: {downsample}")
    return float(pixel_distance) * float(mpp) * float(downsample), MeasurementUnitSpace.MICRON_CALIBRATED


def format_spatial_measurement(
    pixel_value: float,
    *,
    mpp: float | None,
    downsample: float = 1.0,
    is_area: bool = False,
) -> dict[str, Any]:
    """Return a unit-safe measurement dictionary that never fabricates physical units."""
    if mpp is not None and float(mpp) > 0.0 and float(downsample) > 0.0:
        scale = float(mpp) * float(downsample)
        val = float(pixel_value) * (scale ** 2 if is_area else scale)
        return {
            "value": val,
            "units": "um^2" if is_area else "um",
            "unit_space": MeasurementUnitSpace.MICRON_CALIBRATED.value,
            "mpp_effective": scale,
        }
    return {
        "value": float(pixel_value),
        "units": "px^2" if is_area else "px",
        "unit_space": MeasurementUnitSpace.PIXEL_SPACE_ONLY.value,
        "mpp_effective": None,
    }
