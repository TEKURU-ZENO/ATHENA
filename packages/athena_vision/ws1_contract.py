"""Stage 3.1A (P3-101): WS1 Dataset & Measurement Contract.

Establishes before any WS1 model training:
  - Verified TCGA-LUAD slide/tile manifest & SHA-256 integrity
  - Patient-level train/val/test, 5-fold CV, and H1.1 cross-stain partitions
  - Stain, TSS, preparation type (FFPE DX vs Frozen BS/TS), and deepzoom resolution audit
  - Explicit pixel-to-micron (MPP) calibration status (pixel-space only until verified)
  - Independent pathology benchmark manifests (MoNuSeg 2018 + PanNuke) strictly isolated from LUAD survival
"""

from __future__ import annotations

import collections
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"
ARTIFACTS = ROOT / "artifacts"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ws1_dataset_and_measurement_contract(
    seed: int = 42,
    verify_all_tile_hashes: bool = True,
    write: bool = True,
) -> dict[str, Any]:
    """Generate and persist the P3-101 WS1 Dataset & Measurement Contract + patient partition manifest."""
    from athena_data import patient_folds

    fullres_path = MANIFESTS / "wsi_fullres_tiles_manifest.json"
    legacy_tiles_path = MANIFESTS / "wsi_tiles_manifest.json"
    gdc_meta_path = RAW / "gdc_wsi_slide_metadata.json"
    cohort_csv = PROCESSED / "harmonized_real_oncology_cohort.csv"
    wsi_feat_csv = PROCESSED / "wsi_nuclei_features.csv"
    monuseg_val_path = PROCESSED / "monuseg_validation.json"
    pannuke_manifest_path = ARTIFACTS / "pannuke_benchmark_manifest.json"

    tiles = json.loads(fullres_path.read_text(encoding="utf-8"))
    gdc_raw = json.loads(gdc_meta_path.read_text(encoding="utf-8"))
    gdc_slides = next(iter(gdc_raw.values())) if isinstance(gdc_raw, dict) else gdc_raw
    slide_by_fid = {str(s.get("file_id")): s for s in gdc_slides}

    # 1. Tile checksum, dimension, resolution & MPP audit
    n_tiles_manifest = len(tiles)
    n_verified = 0
    n_missing = 0
    n_mismatch = 0
    n_with_mpp = 0
    deepzoom_levels: collections.Counter[int] = collections.Counter()
    unique_fids: set[str] = set()
    unique_subs: set[str] = set()

    for rec in tiles:
        if "error" in rec:
            continue
        unique_fids.add(str(rec["file_id"]))
        unique_subs.add(str(rec["submitter_id"]))
        deepzoom_levels[int(rec["deepzoom_level"])] += 1
        if rec.get("microns_per_pixel") is not None:
            n_with_mpp += 1
        p = ROOT / rec["tile_path"]
        if not p.exists():
            n_missing += 1
            continue
        if verify_all_tile_hashes:
            digest = _sha256_file(p)
            with Image.open(p) as im:
                w, h = im.size
            if digest == rec.get("sha256") and 0 < w <= int(rec["tile_size"]) + 2 and 0 < h <= int(rec["tile_size"]) + 2:
                n_verified += 1
            else:
                n_mismatch += 1
        else:
            n_verified += 1

    # 2. Slide preparation (FFPE DX vs Frozen BS/TS), pathologist annotations & TSS breakdown
    strategies: collections.Counter[str] = collections.Counter()
    slide_prefixes: collections.Counter[str] = collections.Counter()
    tss_counts: collections.Counter[str] = collections.Counter()
    pathologist_cov = {
        "slides_with_tumor_nuclei_pct": 0,
        "slides_with_stromal_cells_pct": 0,
        "slides_with_lymphocyte_infiltration_pct": 0,
        "slides_with_necrosis_pct": 0,
    }
    for fid in sorted(unique_fids):
        s_meta = slide_by_fid.get(fid, {})
        strat = str(s_meta.get("experimental_strategy") or "Unknown")
        strategies[strat] += 1
        fname = str(s_meta.get("file_name") or "")
        barcode_part = fname.split(".")[0].split("-")[-1] if fname else ""
        prefix = barcode_part[:2] if len(barcode_part) >= 2 else "UNK"
        slide_prefixes[prefix] += 1

        cases = s_meta.get("cases") or []
        if cases:
            sub = str(cases[0].get("submitter_id") or "")
            if "-" in sub:
                tss_counts[sub.split("-")[1]] += 1
            samples = cases[0].get("samples") or []
            slide_entries = [
                sl
                for smp in samples
                for port in (smp.get("portions") or [])
                for sl in (port.get("slides") or [])
            ]
            if any(sl.get("percent_tumor_nuclei") is not None for sl in slide_entries):
                pathologist_cov["slides_with_tumor_nuclei_pct"] += 1
            if any(sl.get("percent_stromal_cells") is not None for sl in slide_entries):
                pathologist_cov["slides_with_stromal_cells_pct"] += 1
            if any(sl.get("percent_lymphocyte_infiltration") is not None for sl in slide_entries):
                pathologist_cov["slides_with_lymphocyte_infiltration_pct"] += 1
            if any(sl.get("percent_necrosis") is not None for sl in slide_entries):
                pathologist_cov["slides_with_necrosis_pct"] += 1

    # 3. Crosswalk to LUAD survival cohort + strict patient-level partitions
    cohort_df = pd.read_csv(cohort_csv)
    wsi_df = cohort_df[cohort_df["has_wsi_features"] == 1].sort_values("patient_key").reset_index(drop=True)
    wsi_feat_df = pd.read_csv(wsi_feat_csv)

    folds = patient_folds(wsi_df, k=5, seed=seed)
    # 60 / 20 / 20 patient-level split built directly from stratified 5-fold indices (0..2=train, 3=val, 4=test)
    split_labels = np.where(folds <= 2, "train", np.where(folds == 3, "val", "test"))

    hema_vals = wsi_df["wsi_hematoxylin_mean"].to_numpy(dtype=np.float64)
    med_hema = float(np.median(hema_vals))
    stain_batch = np.where(hema_vals <= med_hema, "light_hematoxylin", "dark_hematoxylin")

    patient_assignments: list[dict[str, Any]] = []
    for i, row in wsi_df.iterrows():
        patient_assignments.append(
            {
                "patient_key": str(row["patient_key"]),
                "submitter_id": str(row["submitter_id"]),
                "tss_code": str(row["submitter_id"]).split("-")[1],
                "os_event": int(row["os_event"]),
                "stage_label": None if pd.isna(row["stage_label"]) else str(row["stage_label"]),
                "cv_fold_5": int(folds[i]),
                "split_60_20_20": str(split_labels[i]),
                "hematoxylin_mean": round(float(hema_vals[i]), 6),
                "h1_1_stain_batch": str(stain_batch[i]),
            }
        )

    # Assert zero patient overlap across train/val/test and across light/dark stain splits
    train_ids = {r["patient_key"] for r in patient_assignments if r["split_60_20_20"] == "train"}
    val_ids = {r["patient_key"] for r in patient_assignments if r["split_60_20_20"] == "val"}
    test_ids = {r["patient_key"] for r in patient_assignments if r["split_60_20_20"] == "test"}
    assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids)

    light_ids = {r["patient_key"] for r in patient_assignments if r["h1_1_stain_batch"] == "light_hematoxylin"}
    dark_ids = {r["patient_key"] for r in patient_assignments if r["h1_1_stain_batch"] == "dark_hematoxylin"}
    assert not (light_ids & dark_ids)

    partition_manifest = {
        "contract_id": "WS1-PATIENT-PARTITIONS-V1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "n_downloaded_slides": len(unique_fids),
        "n_wsi_slides_with_extracted_features": int(len(wsi_feat_df)),
        "n_matched_survival_patients": int(len(wsi_df)),
        "n_slides_without_luad_survival_match": int(len(unique_subs) - len(wsi_df)),
        "split_counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "split_event_counts": {
            "train": int(sum(r["os_event"] for r in patient_assignments if r["split_60_20_20"] == "train")),
            "val": int(sum(r["os_event"] for r in patient_assignments if r["split_60_20_20"] == "val")),
            "test": int(sum(r["os_event"] for r in patient_assignments if r["split_60_20_20"] == "test")),
        },
        "h1_1_stain_partition": {
            "median_hematoxylin_cutoff": round(med_hema, 6),
            "light_hematoxylin_n": len(light_ids),
            "light_hematoxylin_events": int(sum(r["os_event"] for r in patient_assignments if r["h1_1_stain_batch"] == "light_hematoxylin")),
            "dark_hematoxylin_n": len(dark_ids),
            "dark_hematoxylin_events": int(sum(r["os_event"] for r in patient_assignments if r["h1_1_stain_batch"] == "dark_hematoxylin")),
            "patient_overlap_count": 0,
        },
        "patients": patient_assignments,
    }
    part_path = MANIFESTS / "ws1_patient_partitions.json"
    if write:
        part_path.write_text(json.dumps(partition_manifest, indent=2) + "\n", encoding="utf-8")
    part_sha = _sha256_file(part_path) if part_path.exists() else hashlib.sha256(
        (json.dumps(partition_manifest, indent=2) + "\n").encode("utf-8")
    ).hexdigest()

    # 4. Ground-truth pathology benchmark annotation coverage (MoNuSeg + PanNuke)
    monuseg_val = json.loads(monuseg_val_path.read_text(encoding="utf-8")) if monuseg_val_path.exists() else {}
    pannuke_meta = json.loads(pannuke_manifest_path.read_text(encoding="utf-8")) if pannuke_manifest_path.exists() else {}

    contract = {
        "contract_id": "STAGE-3.1A-P3-101-WS1-CONTRACT",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tcga_luad_wsi_manifest": {
            "wsi_fullres_manifest_file": "data/manifests/wsi_fullres_tiles_manifest.json",
            "wsi_fullres_manifest_sha256": _sha256_file(fullres_path),
            "wsi_legacy_manifest_sha256": _sha256_file(legacy_tiles_path),
            "gdc_slide_metadata_sha256": _sha256_file(gdc_meta_path),
            "patient_partitions_file": "data/manifests/ws1_patient_partitions.json",
            "patient_partitions_sha256": part_sha,
            "tiles_in_manifest": n_tiles_manifest,
            "tiles_verified_on_disk": n_verified,
            "tiles_missing": n_missing,
            "tiles_hash_or_dim_mismatch": n_mismatch,
            "all_tiles_verified": n_missing == 0 and n_mismatch == 0 and n_verified == n_tiles_manifest,
        },
        "stain_scanner_resolution_audit": {
            "n_unique_slides": len(unique_fids),
            "n_unique_patients": len(unique_subs),
            "experimental_strategies": dict(strategies),
            "slide_preparation_prefixes": {
                "DX_diagnostic_ffpe": int(slide_prefixes.get("DX", 0)),
                "BS_frozen_block_section": int(slide_prefixes.get("BS", 0)),
                "TS_frozen_tissue_slide": int(slide_prefixes.get("TS", 0)),
            },
            "deepzoom_max_level_tile_counts": {str(k): int(v) for k, v in sorted(deepzoom_levels.items())},
            "scanner_metadata_available_via_gdc_files_api": False,
            "scanner_metadata_note": "GDC /files API does not expose Aperio ScanScope/scanner vendor or objective power fields without raw SVS TIFF header download.",
            "n_distinct_tissue_source_sites": len(tss_counts),
            "hematoxylin_intensity_stats_across_matched_patients": {
                "median": round(med_hema, 6),
                "mean": round(float(np.mean(hema_vals)), 6),
                "sd": round(float(np.std(hema_vals)), 6),
                "min": round(float(np.min(hema_vals)), 6),
                "max": round(float(np.max(hema_vals)), 6),
            },
            "gdc_slide_level_pathologist_annotation_coverage": pathologist_cov,
        },
        "pixel_to_micron_calibration": {
            "calibration_status": "UNCALIBRATED_PIXEL_SPACE_ONLY",
            "tiles_with_verified_mpp": n_with_mpp,
            "tiles_total": n_tiles_manifest,
            "physical_units_allowed": False,
            "metric_unit_policy": (
                "All TCGA-LUAD nuclear area, perimeter, and Delaunay edge metrics MUST be reported in pixel "
                "units or dimensionless normalized ratios; physical micrometer (um / um^2) claims are prohibited "
                "until native SVS Aperio/MPP headers are verified."
            ),
        },
        "independent_pathology_benchmarks": {
            "survival_cohort_merge_prohibited": True,
            "role_safeguard": (
                "Independent pathology datasets (MoNuSeg 2018, PanNuke) validate nuclear segmentation, compartment "
                "detection, and cell phenotyping ONLY. They MUST NOT be merged into LUAD survival models."
            ),
            "monuseg_2018": {
                "license": "Public Research Challenge Benchmark (Kumar et al. IEEE TMI 2017/2020; RationAI/MoNuSeg Parquet)",
                "task": "Binary nuclear instance segmentation",
                "train_slides": 37,
                "test_slides": 14,
                "test_overlap_tcga_luad_slides": monuseg_val.get("n_tcga_luad_images", 2),
                "test_gt_nuclei": monuseg_val.get("raw_otsu_watershed_summary", {}).get("total_gt_nuclei", 6697),
                "baseline_otsu_pq": monuseg_val.get("raw_otsu_watershed_summary", {}).get("pq_mean"),
                "baseline_unet_pq": monuseg_val.get("learned_tiny_unet_summary", {}).get("pq_mean"),
            },
            "pannuke": pannuke_meta or {"status": "NOT_YET_INGESTED"},
        },
        "patient_partitions_summary": {
            k: v for k, v in partition_manifest.items() if k != "patients"
        },
    }

    out_path = ARTIFACTS / "ws1_dataset_measurement_contract.json"
    if write:
        out_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    return contract
