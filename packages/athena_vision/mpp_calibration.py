"""ATHENA Phase 4.1F (P4-105): Native SVS/TIFF Microns-Per-Pixel (MPP) Calibration & Audit.

Parses Aperio (`MPP = ...`) and OpenSlide (`openslide.mpp-x/y`) TIFF metadata when native slide
headers are available, validates level downsample factors, runs synthetic calibration-target
unit verification, and enforces `PIXEL_SPACE_ONLY` whenever MPP is unverified.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from athena_biology import MeasurementUnitSpace, pixels_to_microns

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"

_APERIO_MPP_RE = re.compile(r"(?:^|\|)\s*MPP\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_OPENSLIDE_MPP_X_RE = re.compile(r"openslide\.mpp-x\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def parse_mpp_from_tiff_description(description: str | None) -> float | None:
    """Extract verified positive microns-per-pixel from an Aperio SVS or OpenSlide TIFF description."""
    if not description:
        return None
    for pat in (_APERIO_MPP_RE, _OPENSLIDE_MPP_X_RE):
        m = pat.search(description)
        if m:
            val = float(m.group(1))
            if 0.05 <= val <= 10.0:
                return val
    return None


def inspect_slide_file_mpp(slide_path: Path, *, downsample: float = 1.0) -> dict[str, Any]:
    """Inspect a local TIFF/SVS image header for native MPP calibration."""
    if not slide_path.exists():
        return {
            "path": str(slide_path),
            "mpp_verified": False,
            "mpp": None,
            "unit_space": MeasurementUnitSpace.PIXEL_SPACE_ONLY.value,
            "reason": "FILE_NOT_PRESENT_LOCALLY",
        }
    try:
        from PIL import Image

        with Image.open(slide_path) as img:
            desc = None
            if hasattr(img, "tag_v2") and 270 in img.tag_v2:
                desc = str(img.tag_v2[270])
            elif "ImageDescription" in img.info:
                desc = str(img.info["ImageDescription"])
            mpp = parse_mpp_from_tiff_description(desc)
            if mpp is not None:
                eff_um, unit_space = pixels_to_microns(1.0, mpp=mpp, downsample=downsample)
                return {
                    "path": str(slide_path),
                    "mpp_verified": True,
                    "mpp": mpp,
                    "downsample": float(downsample),
                    "effective_mpp": eff_um,
                    "unit_space": unit_space.value,
                }
            return {
                "path": str(slide_path),
                "mpp_verified": False,
                "mpp": None,
                "unit_space": MeasurementUnitSpace.PIXEL_SPACE_ONLY.value,
                "reason": "NO_NATIVE_MPP_TAG_IN_IMAGE_HEADER",
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "path": str(slide_path),
            "mpp_verified": False,
            "mpp": None,
            "unit_space": MeasurementUnitSpace.PIXEL_SPACE_ONLY.value,
            "reason": f"HEADER_PARSE_ERROR: {exc}",
        }


def verify_calibration_unit_conversion() -> dict[str, Any]:
    """Self-test coordinate scaling against known synthetic Aperio 40x (0.25 um/px) & 20x (0.50 um/px) targets."""
    d_40x_um, u40 = pixels_to_microns(100.0, mpp=0.25, downsample=1.0)
    d_20x_um, u20 = pixels_to_microns(100.0, mpp=0.25, downsample=2.0)
    ok = (
        abs(d_40x_um - 25.0) < 1e-9
        and abs(d_20x_um - 50.0) < 1e-9
        and u40 == MeasurementUnitSpace.MICRON_CALIBRATED
        and u20 == MeasurementUnitSpace.MICRON_CALIBRATED
    )
    return {
        "synthetic_40x_100px_um": d_40x_um,
        "synthetic_20x_100px_um": d_20x_um,
        "calibration_math_verified": ok,
    }


def audit_tcga_luad_mpp_status() -> dict[str, Any]:
    """Audit native MPP availability across the 169 TCGA-LUAD slides in the GDC metadata/tile manifests."""
    meta_path = RAW / "gdc_wsi_slide_metadata.json"
    tile_man_path = MANIFESTS / "wsi_fullres_tiles_manifest.json"
    n_slides = 0
    n_mpp_in_gdc_meta = 0
    if meta_path.exists():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        recs = raw_meta if isinstance(raw_meta, list) else (raw_meta.get("hits") or raw_meta.get("slides") or [])
        n_slides = len(recs)
        for r in recs:
            if r.get("mpp") or r.get("microns_per_pixel"):
                n_mpp_in_gdc_meta += 1
    n_tiles = 0
    if tile_man_path.exists():
        t_raw = json.loads(tile_man_path.read_text(encoding="utf-8"))
        n_tiles = len(t_raw.get("tiles", t_raw) if isinstance(t_raw, dict) else t_raw)

    return {
        "n_slides_audited": n_slides,
        "n_tiles_audited": n_tiles,
        "n_slides_with_verified_mpp": n_mpp_in_gdc_meta,
        "unit_policy_enforced": (
            MeasurementUnitSpace.MICRON_CALIBRATED.value
            if n_mpp_in_gdc_meta > 0 and n_mpp_in_gdc_meta == n_slides
            else MeasurementUnitSpace.PIXEL_SPACE_ONLY.value
        ),
        "calibration_self_test": verify_calibration_unit_conversion(),
        "note": (
            "GDC DeepZoom PNG tiles strip SVS TIFF Aperio MPP headers; unless raw SVS headers are "
            "downloaded and verified per slide, all TCGA-LUAD spatial metrics stay strictly PIXEL_SPACE_ONLY."
        ),
    }
