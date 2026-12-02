"""Phase 2 Data Integrity, Strict Crosswalk, and Zero-Leakage Tests (ATHENA-101 / ATHENA-102)."""

from __future__ import annotations

import json

import pandas as pd
from athena_data import (
    PROCESSED_DIR,
    ROOT,
    build_harmonized_real_cohorts,
    load_oncosg_external_cohort,
    patient_folds,
    verify_crosswalk_and_exclusions,
    verify_full_manifest_integrity,
    verify_wsi_tiles_integrity,
)


def test_real_external_manifest_and_strict_luad_cohort() -> None:
    manifest_path = ROOT / "data" / "manifests" / "raw_data_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["synthetic_data_used"] is False
    src_names = {s["name"] for s in manifest["external_sources"]}
    assert "NCI_GDC_REAL_WSI_FULLRES_TILES_PNG" in src_names
    assert not (ROOT / "data" / "raw" / "uci_wdbc_real_cellular_morphometry.csv").exists()
    assert not (PROCESSED_DIR / "real_longitudinal_trajectories.csv").exists()

    df = build_harmonized_real_cohorts(write=False)
    assert df["patient_key"].is_unique
    assert df["submitter_id"].is_unique
    assert set(df["cohort"].unique()) == {"TCGA-LUAD", "CPTAC-LUAD"}
    # Missing covariates must stay NaN (not silently filled with defaults like age=65 or pack_years=20)
    assert df["pack_years"].isna().sum() > 50
    assert df["age_years"].isna().sum() > 0

    # Verify WSI-matched patient & event counts directly match the benchmark report
    wsi_sub = df[(df["omics_profiled"] == 1) & (df["has_wsi_features"] == 1)]
    rep_path = ROOT / "artifacts" / "ablation_benchmark_report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        t0_wsi = rep["survival_benchmarks_matched_real_wsi"]["tiers"][0]
        assert t0_wsi["n_patients"] == len(wsi_sub)
        assert t0_wsi["n_events"] == int(wsi_sub["os_event"].sum())


def test_real_wsi_graphs_derived_from_observed_pixels() -> None:
    integrity = verify_wsi_tiles_integrity()
    assert integrity["manifest_tiles"] == 224
    assert integrity["missing_on_disk"] == 0
    assert integrity["hash_or_dim_mismatch"] == 0

    wsi_csv = PROCESSED_DIR / "wsi_nuclei_features.csv"
    assert wsi_csv.exists()
    wsi_df = pd.read_csv(wsi_csv)
    assert len(wsi_df) >= 70
    assert (wsi_df["n_nuclei"] >= 100).all()

    first_id = str(wsi_df.iloc[0]["submitter_id"])
    g_path = PROCESSED_DIR / "wsi_graphs" / f"{first_id}.json"
    assert g_path.exists()
    g_data = json.loads(g_path.read_text(encoding="utf-8"))
    assert g_data["origin"] == "DERIVED_FROM_OBSERVED"
    assert len(g_data["tiles"][0]["nodes"]) > 20
    assert len(g_data["tiles"][0]["edges"]) > 20


def test_patient_level_cv_folds_no_overlap() -> None:
    df = build_harmonized_real_cohorts(write=False)
    folds = patient_folds(df, k=5, seed=42)
    assert len(folds) == len(df)
    for k in range(5):
        train_ids = set(df.loc[folds != k, "submitter_id"])
        test_ids = set(df.loc[folds == k, "submitter_id"])
        assert len(train_ids & test_ids) == 0


def test_full_manifest_and_crosswalk_reconciliation() -> None:
    manifest_check = verify_full_manifest_integrity()
    assert manifest_check["synthetic_data_used"] is False
    assert manifest_check["all_verified"] is True
    assert manifest_check["n_sources"] >= 9

    cw_check = verify_crosswalk_and_exclusions()
    assert cw_check["reconciles_raw_equals_included_plus_excluded"] is True
    assert cw_check["strict_exact_or_notfound_joins_only"] is True
    assert cw_check["harmonized_included_total"] == 508

    df_main = build_harmonized_real_cohorts(write=False)
    df_onco = load_oncosg_external_cohort()
    assert df_onco is not None and len(df_onco) >= 290
    assert df_onco["submitter_id"].is_unique
    assert len(set(df_main["submitter_id"]) & set(df_onco["submitter_id"])) == 0
