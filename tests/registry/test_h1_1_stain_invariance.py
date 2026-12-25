"""Tests for Stage 3.1B (H1.1): Stain Normalization, Failure Logging & Governance Guards."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from athena_vision.h1_1_experiment import ARTIFACTS, MANIFESTS, ROOT, run_h1_1_locked_test
from athena_vision.stain_invariance import (
    augment_stain_hed,
    fit_training_reference_template,
    normalize_tile_macenko,
    normalize_tile_vahadane,
)


def test_p3_102a_and_b_stain_preprocessing_failures_and_template_leakage_guard() -> None:
    parts = json.loads((MANIFESTS / "ws1_patient_partitions.json").read_text(encoding="utf-8"))
    train_pks = {p["patient_key"] for p in parts["patients"] if p["split_60_20_20"] == "train"}
    test_pat = next(p for p in parts["patients"] if p["split_60_20_20"] == "test")

    tiles = [r for r in json.loads((MANIFESTS / "wsi_fullres_tiles_manifest.json").read_text(encoding="utf-8")) if "error" not in r]
    train_items = [
        {"patient_key": f"TCGA-LUAD:{t['submitter_id']}", "tile_path": t["tile_path"]}
        for t in tiles
        if f"TCGA-LUAD:{t['submitter_id']}" in train_pks
    ][:6]
    test_tile = next(t for t in tiles if t["submitter_id"] == test_pat["submitter_id"])

    # Reference template governance: any non-training patient must raise PermissionError
    with pytest.raises(PermissionError, match="outside allowed training partition"):
        fit_training_reference_template(
            [{"patient_key": test_pat["patient_key"], "tile_path": test_tile["tile_path"]}],
            train_pks,
            method="macenko",
            template_id="illegal_test_leak",
        )

    ref_m = fit_training_reference_template(train_items, train_pks, method="macenko", template_id="unit_m", max_tiles=4, seed=42)
    ref_v = fit_training_reference_template(train_items, train_pks, method="vahadane", template_id="unit_v", max_tiles=4, seed=42)

    rgb = np.asarray(Image.open(ROOT / train_items[0]["tile_path"]).convert("RGB"))
    res_m = normalize_tile_macenko(rgb, ref_m)
    res_v = normalize_tile_vahadane(rgb, ref_v, seed=42)
    assert res_m.succeeded and res_m.failure_reason is None
    assert res_v.succeeded and res_v.failure_reason is None

    # Explicit failure reporting on blank/white glass tiles (never silent pass)
    blank = np.full((256, 256, 3), 252, dtype=np.uint8)
    fail_m = normalize_tile_macenko(blank, ref_m)
    fail_v = normalize_tile_vahadane(blank, ref_v, seed=42)
    assert fail_m.succeeded is False and fail_m.failure_reason == "EMPTY_OR_LOW_TISSUE"
    assert fail_v.succeeded is False and fail_v.failure_reason == "EMPTY_OR_LOW_TISSUE"

    # Deterministic stain augmentation
    aug1 = augment_stain_hed(rgb, tile_key="demo", aug_idx=0, seed=42)
    aug2 = augment_stain_hed(rgb, tile_key="demo", aug_idx=0, seed=42)
    aug3 = augment_stain_hed(rgb, tile_key="demo", aug_idx=1, seed=42)
    assert np.array_equal(aug1, aug2)
    assert not np.array_equal(aug1, aug3)


def test_p3_102h_locked_test_requires_frozen_config_or_retest_guard(tmp_path, monkeypatch) -> None:
    fake_artifacts = tmp_path / "artifacts"
    fake_artifacts.mkdir()
    monkeypatch.setattr("athena_vision.h1_1_experiment.ARTIFACTS", fake_artifacts)

    with pytest.raises(RuntimeError, match="frozen configuration not found"):
        run_h1_1_locked_test()

    (fake_artifacts / "h1_1_frozen_config.json").write_text('{"selected_arm": "A1"}', encoding="utf-8")
    (fake_artifacts / "h1_1_report.json").write_text('{"already": true}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="already exists"):
        run_h1_1_locked_test(allow_retest=False)


def test_p3_102g_and_h_published_reports_and_honest_gate_verdict() -> None:
    from athena_registry import evaluate_workstream_gates

    frozen = json.loads((ARTIFACTS / "h1_1_frozen_config.json").read_text(encoding="utf-8"))
    val_rep = json.loads((ARTIFACTS / "h1_1_validation_report.json").read_text(encoding="utf-8"))
    test_rep = json.loads((ARTIFACTS / "h1_1_report.json").read_text(encoding="utf-8"))

    assert frozen["validation_test_set_untouched"] is True
    assert frozen["validation_n_train"] == 86 and frozen["validation_n_val"] == 28
    assert val_rep["test_partition_opened"] is False

    nf = test_rep["normalization_failures_full_cohort"]
    assert nf["total_tiles_processed"] == 846
    assert nf["macenko_failures"] == 20
    assert nf["vahadane_failures"] == 14

    lt = test_rep["locked_test_and_full_cross_stain_results"]
    assert set(lt["arms"].keys()) == {"A0", "A1", "A2", "A3", "A4", "A5"}
    assert set(lt["arms"]["A5"]["preparation_stratified_cross_stain"].keys()) == {"DX", "BS", "TS"}

    gate = test_rep["h1_1_acceptance_gate_evaluation"]
    assert gate["verdict"] == "FAILED"
    assert gate["mean_tss_variance_le_010"] is False

    ws_gates = evaluate_workstream_gates()
    assert ws_gates["ws5_unlocked"] is False

    # Stage 3.3 introduced hypothesis supersession, which deliberately changed WHICH hypothesis
    # carries a workstream gate. H1.1 no longer appears in blocking_gates because its successor
    # H1.4 carries the WS1 objective. The protections this assertion originally existed for are
    # unchanged and are checked explicitly below: H1.1 must keep its own FAILED status, must be
    # recorded as superseded rather than quietly dropped, and WS1 must still be blocked.
    from athena_contracts import HypothesisStatus
    from athena_registry import load_hypothesis_registry

    assert load_hypothesis_registry()["H1.1"].status == HypothesisStatus.FAILED, (
        "supersession must never launder a failed hypothesis into a passing one"
    )
    ws1 = ws_gates["workstreams"]["WS1"]
    assert ws1["status"] != "PASSED"
    assert "H1.1" in ws1["superseded_hypotheses"]
    h11 = next(h for h in ws1["hypotheses"] if h["hypothesis_id"] == "H1.1")
    assert h11["status"] == "SUPERSEDED"
    assert "H1.4" in h11["reason"], "the record must name the successor that took over the gate"
    assert any(b.startswith("WS1:") for b in ws_gates["blocking_gates"]), (
        "WS1 must still block WS5 through whichever hypothesis now carries its objective"
    )
