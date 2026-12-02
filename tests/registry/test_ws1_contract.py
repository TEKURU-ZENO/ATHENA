"""Stage 3.1A (P3-101): WS1 Dataset & Measurement Contract Tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from athena_registry import DatasetBoundaryViolationError, get_hypothesis, verify_dataset_boundaries
from athena_vision.ws1_contract import ARTIFACTS, MANIFESTS, PROCESSED, build_ws1_dataset_and_measurement_contract


def test_p3_101_ws1_contract_partitions_and_mpp_safeguards() -> None:
    contract_path = ARTIFACTS / "ws1_dataset_measurement_contract.json"
    part_path = MANIFESTS / "ws1_patient_partitions.json"
    assert contract_path.exists()
    assert part_path.exists()

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    parts = json.loads(part_path.read_text(encoding="utf-8"))

    # 1. Tile checksum and dimension verification
    tm = contract["tcga_luad_wsi_manifest"]
    assert tm["tiles_in_manifest"] == 1014
    assert tm["tiles_verified_on_disk"] == 1014
    assert tm["tiles_hash_or_dim_mismatch"] == 0
    assert tm["all_tiles_verified"] is True

    # 2. Explicit pixel-to-micron calibration guard
    mpp = contract["pixel_to_micron_calibration"]
    assert mpp["calibration_status"] == "UNCALIBRATED_PIXEL_SPACE_ONLY"
    assert mpp["tiles_with_verified_mpp"] == 0
    assert mpp["physical_units_allowed"] is False

    # 3. Zero patient overlap across train/val/test and across H1.1 cross-stain splits
    df_p = pd.DataFrame(parts["patients"])
    assert len(df_p) == 141
    assert df_p["patient_key"].is_unique
    tr = set(df_p[df_p["split_60_20_20"] == "train"]["patient_key"])
    va = set(df_p[df_p["split_60_20_20"] == "val"]["patient_key"])
    te = set(df_p[df_p["split_60_20_20"] == "test"]["patient_key"])
    assert len(tr) + len(va) + len(te) == 141
    assert not (tr & va) and not (tr & te) and not (va & te)

    lt = set(df_p[df_p["h1_1_stain_batch"] == "light_hematoxylin"]["patient_key"])
    dk = set(df_p[df_p["h1_1_stain_batch"] == "dark_hematoxylin"]["patient_key"])
    assert len(lt) == 71 and len(dk) == 70
    assert not (lt & dk)

    # 4. Verify partition IDs match harmonized LUAD cohort exactly and exclude PanNuke
    cohort = pd.read_csv(PROCESSED / "harmonized_real_oncology_cohort.csv")
    wsi_cohort_keys = set(cohort[cohort["has_wsi_features"] == 1]["patient_key"])
    assert set(df_p["patient_key"]) == wsi_cohort_keys

    # 5. Independent multi-class pathology benchmark safeguard & MoNuSeg anchors
    ipb = contract["independent_pathology_benchmarks"]
    assert ipb["survival_cohort_merge_prohibited"] is True
    assert ipb["monuseg_2018"]["baseline_otsu_pq"] == pytest.approx(0.4387, abs=1e-4)
    assert ipb["monuseg_2018"]["baseline_unet_pq"] == pytest.approx(0.4956, abs=1e-4)
    assert set(ipb["pannuke"]["splits"].keys()) == {"fold1", "fold2", "fold3"}
    assert ipb["pannuke"]["splits"]["fold3"]["role"] == "BENCHMARK_TEST"


def test_h1_2_pannuke_test_fold_boundary_and_manifest_hashes() -> None:
    spec = get_hypothesis("H1.2")
    verified = verify_dataset_boundaries(
        spec,
        tuning_datasets=["PANNUKE-FOLD1", "PANNUKE-FOLD2", "TCGA-LUAD-WSI"],
        evaluation_datasets=["PANNUKE-FOLD3", "MONUSEG-2018-TEST", "TCGA-LUAD-WSI"],
        verify_hashes=True,
    )
    assert "PANNUKE-FOLD3:BENCHMARK_TEST" in verified

    with pytest.raises(DatasetBoundaryViolationError, match="PANNUKE-FOLD3"):
        verify_dataset_boundaries(
            spec,
            tuning_datasets=["PANNUKE-FOLD3"],
            evaluation_datasets=["PANNUKE-FOLD3"],
            verify_hashes=False,
        )

    # Fast structural rerun sanity check without re-hashing every PNG
    rebuilt = build_ws1_dataset_and_measurement_contract(seed=42, verify_all_tile_hashes=False, write=False)
    assert rebuilt["patient_partitions_summary"]["n_matched_survival_patients"] == 141
