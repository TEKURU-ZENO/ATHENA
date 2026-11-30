"""Leakage and Real External Provenance Tests for ATHENA."""

from __future__ import annotations

import json
from pathlib import Path

from athena_data import ROOT, build_harmonized_real_cohorts, verify_no_patient_leakage


def test_real_external_manifest_and_zero_synthetic_flag() -> None:
    manifest_path = ROOT / "data" / "manifests" / "raw_data_manifest.json"
    assert manifest_path.exists(), "Raw external data manifest must exist"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["synthetic_data_used"] is False, "Framework validation must not use synthetic data"
    assert len(manifest["external_sources"]) >= 5
    for src in manifest["external_sources"]:
        assert len(src["sha256"]) == 64
        assert src["record_count"] > 0


def test_strict_patient_level_split_zero_leakage() -> None:
    df = build_harmonized_real_cohorts()
    audit = verify_no_patient_leakage(df)
    assert audit["leakage_detected"] is False
    assert audit["train_count"] > 100
    assert audit["calibration_count"] > 20
    assert audit["test_count"] > 30
    assert df["submitter_id"].nunique() == len(df), "Every row in harmonized cohort must be a unique patient"
