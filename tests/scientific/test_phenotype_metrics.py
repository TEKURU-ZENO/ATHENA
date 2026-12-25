"""Verify the H1.2 instance/phenotype metrics against cases with hand-computable answers.

If these drift, every PQ reported for H1.2 is meaningless, so they are checked against
closed-form values rather than golden outputs from the implementation itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from athena_vision.phenotype_metrics import (
    PhenotypeEvaluator,
    aggregated_jaccard_index,
    expected_calibration_error,
    match_instances,
    multiclass_pq,
    panoptic_quality,
)


def _square(canvas: np.ndarray, r0: int, c0: int, size: int, value: int) -> np.ndarray:
    canvas[r0:r0 + size, c0:c0 + size] = value
    return canvas


def test_perfect_prediction_gives_pq_one():
    gt = np.zeros((32, 32), dtype=np.int32)
    _square(gt, 2, 2, 6, 1)
    _square(gt, 20, 20, 6, 2)
    out = panoptic_quality(gt, gt.copy())
    assert out["pq"] == pytest.approx(1.0)
    assert out["dq"] == pytest.approx(1.0)
    assert out["sq"] == pytest.approx(1.0)
    assert (out["tp"], out["fp"], out["fn"]) == (2, 0, 0)


def test_empty_prediction_is_zero_not_nan():
    gt = np.zeros((16, 16), dtype=np.int32)
    _square(gt, 2, 2, 4, 1)
    out = panoptic_quality(gt, np.zeros_like(gt))
    assert out["defined"] is True
    assert out["pq"] == 0.0
    assert out["fn"] == 1


def test_both_empty_is_undefined():
    z = np.zeros((16, 16), dtype=np.int32)
    out = panoptic_quality(z, z.copy())
    assert out["defined"] is False
    assert np.isnan(out["pq"])


def test_iou_threshold_rejects_weak_overlap():
    # 6x6 gt, prediction shifted so IoU = 12/60 = 0.2, below the 0.5 matching threshold.
    gt = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
    pred = _square(np.zeros((24, 24), dtype=np.int32), 4, 8, 6, 1)
    m = match_instances(gt, pred)
    assert m["tp"] == 0
    assert m["fp"] == 1 and m["fn"] == 1


def test_partial_overlap_above_threshold_matches_with_known_iou():
    # gt 10x10 = 100 px; pred 10x10 shifted by 1 column -> intersection 90, union 110.
    gt = _square(np.zeros((32, 32), dtype=np.int32), 5, 5, 10, 1)
    pred = _square(np.zeros((32, 32), dtype=np.int32), 5, 6, 10, 1)
    m = match_instances(gt, pred)
    assert m["tp"] == 1
    assert m["matches"][0][2] == pytest.approx(90 / 110)
    out = panoptic_quality(gt, pred)
    assert out["sq"] == pytest.approx(90 / 110)
    assert out["dq"] == pytest.approx(1.0)


def test_one_hit_one_miss_gives_expected_dq():
    gt = np.zeros((40, 40), dtype=np.int32)
    _square(gt, 2, 2, 6, 1)
    _square(gt, 20, 20, 6, 2)
    pred = _square(np.zeros((40, 40), dtype=np.int32), 2, 2, 6, 1)
    out = panoptic_quality(gt, pred)
    # TP=1, FP=0, FN=1 -> DQ = 1 / (1 + 0 + 0.5) = 2/3, SQ = 1.0
    assert out["dq"] == pytest.approx(2 / 3)
    assert out["sq"] == pytest.approx(1.0)
    assert out["pq"] == pytest.approx(2 / 3)


def test_aji_perfect_and_disjoint():
    gt = _square(np.zeros((32, 32), dtype=np.int32), 4, 4, 8, 1)
    assert aggregated_jaccard_index(gt, gt.copy()) == pytest.approx(1.0)
    disjoint = _square(np.zeros((32, 32), dtype=np.int32), 20, 20, 8, 1)
    # No overlap: intersection 0, union = 64 (gt) + 64 (unmatched pred) = 128.
    assert aggregated_jaccard_index(gt, disjoint) == pytest.approx(0.0)


def test_aji_known_partial_value():
    gt = _square(np.zeros((32, 32), dtype=np.int32), 5, 5, 10, 1)
    pred = _square(np.zeros((32, 32), dtype=np.int32), 5, 6, 10, 1)
    assert aggregated_jaccard_index(gt, pred) == pytest.approx(90 / 110)


def test_multiclass_pq_separates_classes():
    gt_inst = np.zeros((40, 40), dtype=np.int32)
    _square(gt_inst, 2, 2, 6, 1)
    _square(gt_inst, 20, 20, 6, 2)
    gt_type = np.zeros((40, 40), dtype=np.uint8)
    _square(gt_type, 2, 2, 6, 1)   # Neoplastic
    _square(gt_type, 20, 20, 6, 2)  # Inflammatory

    # Prediction gets geometry right but calls the second nucleus Neoplastic too.
    pred_type = np.zeros((40, 40), dtype=np.uint8)
    _square(pred_type, 2, 2, 6, 1)
    _square(pred_type, 20, 20, 6, 1)

    per_class = multiclass_pq(gt_inst, gt_type, gt_inst.copy(), pred_type)
    assert per_class["Neoplastic"]["pq"] == pytest.approx(2 / 3)  # 1 TP, 1 FP
    assert per_class["Inflammatory"]["pq"] == 0.0                 # 1 FN, nothing predicted
    assert per_class["Dead"]["defined"] is False                  # absent from both sides


def test_evaluator_confusion_and_multiclass_f1():
    gt_inst = np.zeros((40, 40), dtype=np.int32)
    _square(gt_inst, 2, 2, 6, 1)
    _square(gt_inst, 20, 20, 6, 2)
    gt_type = np.zeros((40, 40), dtype=np.uint8)
    _square(gt_type, 2, 2, 6, 1)
    _square(gt_type, 20, 20, 6, 2)

    pred_type = np.zeros((40, 40), dtype=np.uint8)
    _square(pred_type, 2, 2, 6, 1)
    _square(pred_type, 20, 20, 6, 1)

    ev = PhenotypeEvaluator()
    ev.add(gt_inst, gt_type, gt_inst.copy(), pred_type)
    s = ev.summary()

    assert s["detection"]["f1"] == pytest.approx(1.0)       # both nuclei localised
    assert s["phenotype_classification"]["accuracy_on_matched"] == pytest.approx(0.5)
    # One of two matched instances typed correctly -> multi-class F1 = 0.5
    assert s["multiclass_detection"]["f1"] == pytest.approx(0.5)
    cm = np.array(s["phenotype_classification"]["confusion_matrix"])
    assert cm[0, 0] == 1 and cm[1, 0] == 1


def test_mpq_class_first_averages_over_classes_not_instances():
    """The class-first ordering must not let a common class dilute a rare one.

    This is a property of `mpq_class_first` specifically. The primary `mpq` is patch-first
    (the published PanNuke ordering), which deliberately weights a class by how often it
    actually occurs, so it does NOT have this property -- see
    test_both_mpq_orderings_are_reported_and_differ_on_rare_classes.
    """
    ev = PhenotypeEvaluator()
    for _ in range(9):
        inst = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
        typ = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 1)
        ev.add(inst, typ, inst.copy(), typ.copy())          # Neoplastic, perfect
    inst = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
    gt_typ = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 4)   # Dead
    pred_typ = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 1)  # called Neoplastic
    ev.add(inst, gt_typ, inst.copy(), pred_typ)

    s = ev.summary()
    assert s["per_class_pq"]["Dead"] == 0.0
    # Dead scoring 0 drags class-first mPQ well below the binary PQ of 1.0, even though it is
    # only 1 of 10 instances.
    assert s["binary_pq"] == pytest.approx(1.0)
    assert s["mpq_class_first"] < 0.75


def test_ece_perfectly_calibrated_is_near_zero():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, size=20000)
    correct = rng.uniform(size=20000) < conf
    out = expected_calibration_error(conf, correct)
    assert out["ece"] < 0.02


def test_ece_overconfident_is_large():
    conf = np.full(1000, 0.99)
    correct = np.zeros(1000, dtype=bool)
    correct[:500] = True
    out = expected_calibration_error(conf, correct)
    assert out["ece"] == pytest.approx(0.49, abs=0.01)


# ======================================================================================
# Regression tests for defects found in the Stage 3.1C code review.
# Each of these produced a wrong number before the fix; none was covered above.
# ======================================================================================


def test_sq_is_undefined_not_zero_when_nothing_matches():
    """SQ is mean IoU over matched pairs; with no match it is undefined.

    Reporting 0.0 misattributes a pure detection failure to boundary quality, and averaging
    that 0.0 in drags the reported segmentation quality below the truth.
    """
    gt = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
    out = panoptic_quality(gt, np.zeros_like(gt))
    assert out["pq"] == 0.0
    assert out["dq"] == 0.0
    assert np.isnan(out["sq"])


def test_binary_sq_ignores_patches_with_no_matches():
    ev = PhenotypeEvaluator()
    perfect = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
    ptype = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 1)
    ev.add(perfect, ptype, perfect.copy(), ptype.copy())
    ev.add(perfect, ptype, np.zeros_like(perfect), np.zeros_like(ptype))
    s = ev.summary()
    # Mean SQ over matched pairs is 1.0; the complete miss must not pull it to 0.5.
    assert s["binary_sq"] == pytest.approx(1.0)
    assert s["binary_pq"] == pytest.approx(0.5)


def test_f1_is_zero_not_nan_when_precision_and_recall_are_zero():
    """`if prec and rec` treated 0.0 as missing and reported NaN for total failure."""
    gt = _square(np.zeros((24, 24), dtype=np.int32), 2, 2, 6, 1)
    gtype = _square(np.zeros((24, 24), dtype=np.uint8), 2, 2, 6, 1)
    pred = _square(np.zeros((24, 24), dtype=np.int32), 16, 16, 6, 1)
    ptype = _square(np.zeros((24, 24), dtype=np.uint8), 16, 16, 6, 1)
    ev = PhenotypeEvaluator()
    ev.add(gt, gtype, pred, ptype)
    s = ev.summary()
    assert s["detection"]["tp"] == 0
    assert s["detection"]["f1"] == 0.0, "total detection failure must score 0.0, not NaN"
    assert s["multiclass_detection"]["f1"] == 0.0


def test_both_mpq_orderings_are_reported_and_differ_on_rare_classes():
    """class-first weights a rare class at a flat 1/5; patch-first weights it by occurrence.

    Only patch-first is comparable to the published PanNuke/HoVer-Net mPQ, so the two must be
    reported separately rather than conflated.
    """
    ev = PhenotypeEvaluator()
    for _ in range(9):
        inst = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
        typ = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 1)
        ev.add(inst, typ, inst.copy(), typ.copy())
    inst = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
    gt_typ = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 4)
    pred_typ = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 1)
    ev.add(inst, gt_typ, inst.copy(), pred_typ)

    s = ev.summary()
    assert "mpq_patch_first" in s and "mpq_class_first" in s
    assert s["mpq"] == s["mpq_patch_first"], "primary mPQ must be the patch-first ordering"
    # Dead appears in 1 of 10 patches. class-first gives it 1/2 of the defined-class weight
    # here, patch-first only the single patch, so patch-first must be the higher number.
    assert s["mpq_patch_first"] > s["mpq_class_first"]
    assert s["mpq_aggregation"]["primary"] == "patch_first"


def test_mpq_records_how_many_classes_were_averaged():
    """A class absent from both GT and prediction silently shrinks the average."""
    ev = PhenotypeEvaluator()
    inst = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
    typ = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 1)
    ev.add(inst, typ, inst.copy(), typ.copy())
    s = ev.summary()
    agg = s["mpq_aggregation"]
    assert agg["n_classes_averaged_class_first"] == 1, (
        "only Neoplastic was present, so the average covers 1 class and must say so"
    )
    assert agg["n_patches_contributing_per_class"]["Dead"] == 0


def test_multiclass_counts_use_detection_tp_not_confusion_sum():
    """A matched pair with no typable pixel must not vanish from mc_fp/mc_fn."""
    gt = _square(np.zeros((24, 24), dtype=np.int32), 4, 4, 6, 1)
    gtype = _square(np.zeros((24, 24), dtype=np.uint8), 4, 4, 6, 1)
    pred = gt.copy()
    ptype = np.zeros((24, 24), dtype=np.uint8)  # all background: untypable
    ev = PhenotypeEvaluator()
    ev.add(gt, gtype, pred, ptype)
    s = ev.summary()
    assert s["detection"]["tp"] == 1
    mc = s["multiclass_detection"]
    # The instance was found but could not be typed: it is a multi-class miss, not nothing.
    assert mc["tp"] == 0
    assert mc["fp"] == 1 and mc["fn"] == 1
    assert mc["f1"] == 0.0
