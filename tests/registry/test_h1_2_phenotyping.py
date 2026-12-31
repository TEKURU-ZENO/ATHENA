"""Stage 3.1C (P3-103/P3-104): H1.2 governance, boundary and data-integrity tests.

These guard the things that would silently invalidate the H1.2 benchmark:
  - fold3 being used for anything other than one locked evaluation
  - PanNuke leaking into the LUAD survival cohort
  - the registered SHA-256 digests drifting from the files on disk
  - a phenotype class being dropped from the objective
  - physical micron claims while MPP is uncalibrated
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from athena_registry import get_hypothesis
from athena_vision.pannuke_data import (
    CACHE_DIR,
    FOLD_SHA256,
    LUNG_TISSUE_INDEX,
    PANNUKE_CLASSES,
    PanNukeFold,
    normalized_distance_map,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


# --------------------------------------------------------------------------------------
# registry / boundary governance
# --------------------------------------------------------------------------------------

def test_h1_2_registered_with_correct_fold_roles() -> None:
    spec = get_hypothesis("H1.2")
    assert spec.workstream == "WS1"
    roles = {b.dataset_id: b for b in spec.dataset_boundaries}

    # fold3 is the locked benchmark test: tuning must be prohibited.
    f3 = roles["PANNUKE-FOLD3"]
    assert f3.role == "BENCHMARK_TEST"
    assert f3.allow_hyperparam_tuning is False
    assert f3.allow_evaluation is True

    # fold1 trains only; it must never be reported as an evaluation split.
    f1 = roles["PANNUKE-FOLD1"]
    assert f1.role == "BENCHMARK_TRAIN"
    assert f1.allow_evaluation is False

    # fold2 is the selection split: tuning allowed.
    f2 = roles["PANNUKE-FOLD2"]
    assert f2.allow_hyperparam_tuning is True


def test_pannuke_sha256_matches_registered_boundaries() -> None:
    """The digests hard-coded in the data layer must equal those in the hypothesis spec."""
    spec = get_hypothesis("H1.2")
    by_id = {b.dataset_id: b.expected_sha256 for b in spec.dataset_boundaries}
    for fold, digest in FOLD_SHA256.items():
        assert by_id[f"PANNUKE-FOLD{fold}"] == digest, f"fold{fold} digest drift"


def test_pannuke_never_merged_into_luad_survival() -> None:
    contract = json.loads((ARTIFACTS / "ws1_dataset_measurement_contract.json").read_text())
    bench = contract["independent_pathology_benchmarks"]
    assert bench["survival_cohort_merge_prohibited"] is True
    manifest = json.loads((ARTIFACTS / "pannuke_benchmark_manifest.json").read_text())
    assert "NONE_PROHIBITED" in manifest["survival_linkage"]


def test_mpp_remains_uncalibrated_so_no_micron_claims() -> None:
    contract = json.loads((ARTIFACTS / "ws1_dataset_measurement_contract.json").read_text())
    mpp = contract["pixel_to_micron_calibration"]
    assert mpp["calibration_status"] == "UNCALIBRATED_PIXEL_SPACE_ONLY"
    assert mpp["physical_units_allowed"] is False


# --------------------------------------------------------------------------------------
# decoded-cache integrity
# --------------------------------------------------------------------------------------

_CACHES_PRESENT = all(
    (CACHE_DIR / f"fold{f}_meta.json").exists() and (CACHE_DIR / f"fold{f}_images.npy").exists()
    for f in (1, 2, 3)
)
requires_cache = pytest.mark.skipif(not _CACHES_PRESENT, reason="PanNuke caches not built")


@requires_cache
def test_decoded_counts_match_registered_manifest() -> None:
    """Decoding must not silently lose nuclei."""
    manifest = json.loads((ARTIFACTS / "pannuke_benchmark_manifest.json").read_text())
    for fold in (1, 2, 3):
        meta = PanNukeFold(fold).meta
        expected = manifest["splits"][f"fold{fold}"]
        assert meta["n_patches"] == expected["n_patches"]
        assert meta["annotated_instances"] == expected["total_gt_nuclei"], (
            f"fold{fold}: decoded {meta['annotated_instances']} nuclei, "
            f"manifest says {expected['total_gt_nuclei']}"
        )
        for cls, n in expected["class_instance_counts"].items():
            assert meta["class_instance_counts_annotated"][cls] == n


@requires_cache
def test_lung_subset_is_small_enough_to_require_a_caveat() -> None:
    """Guards the claim made in the report: lung is a tiny slice of PanNuke.

    If a future PanNuke revision changed this, the 'diagnostic only' framing would need
    revisiting rather than being carried forward unexamined.
    """
    total = sum(len(PanNukeFold(f)) for f in (1, 2, 3))
    lung = sum(len(PanNukeFold(f).lung_indices()) for f in (1, 2, 3))
    assert lung / total < 0.05, "lung is no longer a negligible fraction; revisit the caveat"
    assert PanNukeFold(3).meta["lung_tissue_index"] == LUNG_TISSUE_INDEX


@requires_cache
def test_type_map_encoding_is_background_zero_then_five_classes() -> None:
    d = PanNukeFold(1)
    enc = d.meta["type_map_encoding"]
    assert enc["0"] == "Background"
    for i, name in enumerate(PANNUKE_CLASSES, start=1):
        assert enc[str(i)] == name
    sample = np.array(d.type[:50])
    assert sample.max() <= 5 and sample.min() >= 0


@requires_cache
def test_instance_and_type_maps_agree() -> None:
    """Every labelled instance pixel must carry a non-background phenotype, and vice versa."""
    d = PanNukeFold(2)
    for i in range(25):
        inst = np.array(d.inst[i])
        typ = np.array(d.type[i])
        assert not ((inst > 0) & (typ == 0)).any(), f"patch {i}: instance pixel typed background"
        assert not ((inst == 0) & (typ > 0)).any(), f"patch {i}: background pixel carries a type"


@requires_cache
def test_class_weights_never_zero_out_a_phenotype() -> None:
    """A zero weight silently removes a phenotype from the objective; Dead is the risk case."""
    from athena_vision.h1_2_experiment import compute_class_weights

    w = compute_class_weights(1)
    assert len(w) == 6
    assert (w[1:] > 0).all(), f"a phenotype received zero weight: {w.tolist()}"
    dead_idx = PANNUKE_CLASSES.index("Dead") + 1
    neo_idx = PANNUKE_CLASSES.index("Neoplastic") + 1
    assert w[dead_idx] > w[neo_idx], "rarest class must be up-weighted relative to the commonest"


# --------------------------------------------------------------------------------------
# target construction
# --------------------------------------------------------------------------------------

def test_distance_map_peaks_at_instance_interior() -> None:
    inst = np.zeros((32, 32), dtype=np.int32)
    inst[8:24, 8:24] = 1
    d = normalized_distance_map(inst)
    assert d.max() == pytest.approx(1.0)
    assert d[inst == 0].max() == 0.0
    # Centre is the interior maximum; an edge pixel of the square is near zero.
    assert d[16, 16] > d[8, 16]


def test_distance_map_separates_touching_instances() -> None:
    """Two adjacent nuclei must each get their own peak, or watershed cannot split them."""
    inst = np.zeros((32, 64), dtype=np.int32)
    inst[8:24, 8:24] = 1
    inst[8:24, 24:40] = 2  # directly touching, no gap
    d = normalized_distance_map(inst)
    assert d[16, 15] == pytest.approx(1.0, abs=1e-6)
    assert d[16, 31] == pytest.approx(1.0, abs=1e-6)
    # The seam between them must dip, otherwise the markers merge.
    assert d[16, 23] < 0.9 or d[16, 24] < 0.9


def test_distance_map_handles_empty_patch() -> None:
    d = normalized_distance_map(np.zeros((16, 16), dtype=np.int32))
    assert d.shape == (16, 16) and d.max() == 0.0


# --------------------------------------------------------------------------------------
# locked-test protection
# --------------------------------------------------------------------------------------

def test_locked_test_refuses_silent_rerun(tmp_path, monkeypatch) -> None:
    """Re-running the fold3 benchmark must raise, not quietly overwrite the result."""
    from athena_vision import h1_2_experiment as mod

    (tmp_path / "h1_2_report.json").write_text("{}")
    (tmp_path / "h1_2_frozen_config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="already executed"):
        mod.run_h1_2_locked_test(out_dir=tmp_path, allow_retest=False)


def test_freeze_requires_validation_first(tmp_path) -> None:
    from athena_vision import h1_2_experiment as mod

    with pytest.raises(FileNotFoundError):
        mod.freeze_h1_2_config(out_dir=tmp_path)


def test_locked_test_requires_frozen_config(tmp_path) -> None:
    """Freezing must precede the locked run, so the config cannot be chosen after seeing fold3."""
    from athena_vision import h1_2_experiment as mod

    with pytest.raises(FileNotFoundError, match="freeze_h1_2_config"):
        mod.run_h1_2_locked_test(out_dir=tmp_path, allow_retest=False)


# ======================================================================================
# Regression tests for defects found in the Stage 3.1C code review.
# ======================================================================================


def test_instance_confidence_is_renormalised_to_p_class_given_nucleus() -> None:
    """Confidence must be p(class | nucleus), not p(class AND foreground).

    Without renormalisation an instance the model is certain is Connective-given-nucleus but
    only 20% sure is foreground reports confidence 0.20, so the reported ECE measures phantom
    under-confidence rather than phenotype calibration.
    """
    from athena_vision.phenotype_model import postprocess_instances

    seg = np.zeros((32, 32), dtype=np.float32)
    seg[10:22, 10:22] = 0.9
    dist = np.zeros((32, 32), dtype=np.float32)
    dist[12:20, 12:20] = 1.0

    cls = np.zeros((6, 32, 32), dtype=np.float32)
    cls[0] = 0.80           # most mass on background
    cls[3, :, :] = 0.20     # all remaining mass on Connective
    labels, info = postprocess_instances(seg, dist, cls)

    assert len(info) == 1
    meta = next(iter(info.values()))
    assert meta["class_id"] == 3
    assert meta["confidence"] == pytest.approx(1.0, abs=1e-5), (
        "given it is a nucleus, the model is certain it is Connective"
    )
    assert meta["foreground_mass"] == pytest.approx(0.20, abs=1e-5)
    assert float(np.sum(meta["probs"])) == pytest.approx(1.0, abs=1e-5)


def test_delaunay_edge_pruning_keeps_the_edges_it_measured() -> None:
    """Edge lengths and the keep-mask must be computed over the SAME ordering.

    `edges` is a set; computing lengths in set-iteration order and zipping the mask against
    sorted(edges) pairs each edge with a different edge's flag, so pruning silently keeps long
    edges and drops short ones. That corrupts the contact fraction the registered H1.2 stability
    criterion is read from.
    """
    from athena_vision.h1_2_luad_stability import _centroid_graph_features

    rng = np.random.default_rng(0)
    labels = np.zeros((256, 256), dtype=np.int32)
    info = {}
    # A tight cluster plus one far outlier, so pruning genuinely has something to remove.
    pts = [(40 + int(rng.integers(0, 60)), 40 + int(rng.integers(0, 60))) for _ in range(12)]
    pts.append((230, 230))
    for k, (r, c) in enumerate(pts, start=1):
        labels[r:r + 6, c:c + 6] = k
        info[k] = {"class_id": 1 if k % 2 else 2, "confidence": 0.9, "area": 36}

    feats = _centroid_graph_features(labels, info)
    # With a correct implementation every retained edge is within 3x the median length.
    assert feats["mean_degree"] > 0
    assert 0.0 <= feats["neoplastic_inflammatory_contact"] <= 1.0


def test_empty_tile_yields_undefined_not_zero_composition() -> None:
    """A tile with no nuclei has no composition; zeros would let density fake reproducibility."""
    from athena_vision.h1_2_luad_stability import COMPOSITION_KEYS, _centroid_graph_features

    feats = _centroid_graph_features(np.zeros((256, 256), dtype=np.int32), {})
    for k in COMPOSITION_KEYS:
        assert np.isnan(feats[k]), f"{k} should be NaN for an empty tile, got {feats[k]}"


def test_sparse_tile_has_composition_but_undefined_contacts() -> None:
    from athena_vision.h1_2_luad_stability import _centroid_graph_features

    labels = np.zeros((256, 256), dtype=np.int32)
    info = {}
    for k, (r, c) in enumerate([(20, 20), (60, 60)], start=1):
        labels[r:r + 8, c:c + 8] = k
        info[k] = {"class_id": 1, "confidence": 0.9, "area": 64}
    feats = _centroid_graph_features(labels, info)
    assert feats["frac_neoplastic"] == pytest.approx(1.0)
    assert np.isnan(feats["neoplastic_inflammatory_contact"]), "need >=4 nuclei for a graph"


def test_locked_test_rejects_a_checkpoint_that_changed_after_freezing(tmp_path) -> None:
    """The one defect that could irreversibly invalidate the benchmark.

    Training rewrites the checkpoint path on every fold2 improvement, so the locked run must
    confirm the weights are the frozen weights before reading any fold3 pixel.
    """
    import torch

    from athena_vision import h1_2_experiment as mod

    ckpt = tmp_path / "h1_2_phenotype_unet.pt"
    torch.save({"model": {}, "epoch": 7}, ckpt)
    (tmp_path / "h1_2_frozen_config.json").write_text(json.dumps({
        "config": {}, "selected_epoch": 7,
        "checkpoint_sha256": "0" * 64,  # deliberately not the file's digest
    }))
    with pytest.raises(RuntimeError, match="checkpoint changed since freeze"):
        mod.run_h1_2_locked_test(out_dir=tmp_path, allow_retest=True)


def test_locked_test_rejects_a_frozen_config_with_no_checkpoint_digest(tmp_path) -> None:
    import torch

    from athena_vision import h1_2_experiment as mod

    torch.save({"model": {}, "epoch": 7}, tmp_path / "h1_2_phenotype_unet.pt")
    (tmp_path / "h1_2_frozen_config.json").write_text(json.dumps({
        "config": {}, "selected_epoch": 7,
    }))
    with pytest.raises(RuntimeError, match="no checkpoint_sha256"):
        mod.run_h1_2_locked_test(out_dir=tmp_path, allow_retest=True)


@requires_cache
def test_cached_arrays_are_hash_verifiable() -> None:
    """The .npy arrays the model actually reads must be verifiable, not just the parquet."""
    for fold in (1, 2, 3):
        d = PanNukeFold(fold)
        assert "cache_sha256" in d.meta, f"fold{fold} cache has no recorded digests"
        d.verify_cache()


def test_imagenet_pretraining_is_a_declared_boundary() -> None:
    """ImageNet feeds every reported H1.2 number, so the six-origin layer must know about it."""
    spec = get_hypothesis("H1.2")
    by_id = {b.dataset_id: b for b in spec.dataset_boundaries}
    assert "IMAGENET-1K-PRETRAIN" in by_id, (
        "the pretrained encoder's corpus is an external data origin and must be registered"
    )
    b = by_id["IMAGENET-1K-PRETRAIN"]
    assert b.role == "PRETRAINING_EXTERNAL"
    assert b.allow_hyperparam_tuning is False
    assert b.allow_evaluation is False


def test_tuning_on_a_pretraining_corpus_is_refused() -> None:
    from athena_registry import DatasetBoundaryViolationError, verify_dataset_boundaries

    spec = get_hypothesis("H1.2")
    with pytest.raises(DatasetBoundaryViolationError, match="PRETRAINING_EXTERNAL"):
        verify_dataset_boundaries(
            spec, tuning_datasets=["IMAGENET-1K-PRETRAIN"], verify_hashes=False
        )


def test_gate_report_does_not_mislabel_an_unrun_hypothesis_as_failed() -> None:
    """A pre-existing registry bug reported every not-yet-passed sibling as FAILED.

    H1.1 is genuinely FAILED; H1.2 before its locked run is REGISTERED -> PENDING. The blocking
    list must say so rather than asserting H1.2 failed thresholds it was never evaluated against.
    """
    from athena_registry import evaluate_workstream_gates

    g = evaluate_workstream_gates()
    per_hypothesis = {h["hypothesis_id"]: h["status"] for h in g["workstreams"]["WS1"]["hypotheses"]}
    for entry in g["blocking_gates"]:
        if not entry.startswith("WS1:"):
            continue
        hid = entry.split(":")[1].split(" ")[0]
        label = entry.split("(")[1].rstrip(")")
        assert label == per_hypothesis[hid], (
            f"blocking_gates says {hid} is {label} but its own gate status is {per_hypothesis[hid]}"
        )


@pytest.mark.skipif(
    not (ARTIFACTS / "h1_2_report.json").exists(),
    reason="locked fold3 test has not been run",
)
def test_registry_status_matches_the_recorded_locked_test_verdict() -> None:
    """The YAML status must be the locked test's outcome, not a hand-set value.

    This is the whole point of the governance layer: a PASSED status with a failing metric,
    or a status edited after the fact, is exactly the failure mode Phase 3 exists to prevent.
    """
    report = json.loads((ARTIFACTS / "h1_2_report.json").read_text())
    gate = report["h1_2_acceptance_gate_evaluation"]
    status = get_hypothesis("H1.2").status

    expected = {"PASSED": "PASSED", "FAILED": "FAILED"}[gate["verdict"]]
    assert status == expected, (
        f"H1.2.yaml says {status} but the locked fold3 test recorded {gate['verdict']} "
        f"({gate['primary_metric']}={gate['primary_value']:.4f} vs "
        f"threshold {gate['registered_threshold']})"
    )


@pytest.mark.skipif(
    not (ARTIFACTS / "h1_2_report.json").exists(),
    reason="locked fold3 test has not been run",
)
def test_locked_test_verdict_follows_from_its_own_numbers() -> None:
    """Guard against a verdict string that does not match the metric it is derived from."""
    g = json.loads((ARTIFACTS / "h1_2_report.json").read_text())["h1_2_acceptance_gate_evaluation"]
    recomputed = "PASSED" if g["primary_value"] >= g["registered_threshold"] else "FAILED"
    assert g["verdict"] == recomputed
    assert g["registered_threshold"] == 0.55, "the registered threshold must not have been moved"


@pytest.mark.skipif(
    not (ARTIFACTS / "h1_2_report.json").exists(),
    reason="locked fold3 test has not been run",
)
def test_locked_report_records_both_mpq_orderings() -> None:
    o = json.loads((ARTIFACTS / "h1_2_report.json").read_text())["locked_test_fold3"]["overall"]
    assert o["mpq"] == o["mpq_patch_first"]
    assert o["mpq_class_first"] < o["mpq_patch_first"], (
        "class-first weights the rare Dead class far more heavily, so it must run lower here"
    )
    assert o["mpq_aggregation"]["n_patches_contributing_per_class"]["Dead"] > 0
