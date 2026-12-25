"""ATHENA WS1 Stage 3.1C (H1.2): instance and phenotype evaluation metrics.

Implements the metrics used by the PanNuke benchmark so ATHENA numbers are comparable to the
published literature rather than to a bespoke scoring scheme:

  bPQ   binary panoptic quality  - all nuclei pooled into one class
  mPQ   multi-class PQ           - PQ computed per phenotype, then averaged over classes
  AJI   aggregated Jaccard index
  detection P / R / F1 at IoU > 0.5, plus per-class precision / recall / F1
  confusion matrix over matched instance pairs
  ECE   expected calibration error of the per-instance phenotype confidence

PQ follows Kirillov et al.: at IoU > 0.5 the instance matching is provably unique, so greedy
matching on the IoU table is exact.

    PQ = (sum of IoU over matched pairs) / (TP + 0.5 FP + 0.5 FN) = DQ x SQ
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .pannuke_data import PANNUKE_CLASSES


def _instance_iou_table(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """IoU for every (gt instance, pred instance) pair that shares at least one pixel."""
    gt_ids = [int(v) for v in np.unique(gt) if v != 0]
    pred_ids = [int(v) for v in np.unique(pred) if v != 0]
    if not gt_ids or not pred_ids:
        return np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64), gt_ids, pred_ids

    n_g, n_p = len(gt_ids), len(pred_ids)
    # Dense remap of sparse instance ids to contiguous 0..n-1 rows/cols.
    g_remap = np.zeros(int(gt.max()) + 1, dtype=np.int64)
    g_remap[np.asarray(gt_ids)] = np.arange(n_g)
    p_remap = np.zeros(int(pred.max()) + 1, dtype=np.int64)
    p_remap[np.asarray(pred_ids)] = np.arange(n_p)

    gt_area = np.bincount(gt.reshape(-1), minlength=int(gt.max()) + 1)[np.asarray(gt_ids)].astype(np.int64)
    pred_area = np.bincount(pred.reshape(-1), minlength=int(pred.max()) + 1)[np.asarray(pred_ids)].astype(np.int64)

    # Joint histogram over overlapping pixels, as a single flattened bincount.
    overlap = np.zeros((n_g, n_p), dtype=np.int64)
    both = (gt != 0) & (pred != 0)
    if both.any():
        gi = g_remap[gt[both]]
        pi = p_remap[pred[both]]
        flat = np.bincount(gi * n_p + pi, minlength=n_g * n_p)
        overlap = flat.reshape(n_g, n_p).astype(np.int64)

    union = gt_area[:, None] + pred_area[None, :] - overlap
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, overlap / union, 0.0)
    return iou, gt_ids, pred_ids


def match_instances(gt: np.ndarray, pred: np.ndarray, iou_thresh: float = 0.5) -> dict[str, Any]:
    """Unique instance matching at IoU > 0.5."""
    iou, gt_ids, pred_ids = _instance_iou_table(gt, pred)
    matches: list[tuple[int, int, float]] = []
    if iou.size:
        # Above 0.5 each gt matches at most one pred and vice versa, so argmax is sufficient.
        pairs = np.argwhere(iou > iou_thresh)
        used_g: set[int] = set()
        used_p: set[int] = set()
        for g_i, p_i in sorted(pairs.tolist(), key=lambda ij: -iou[ij[0], ij[1]]):
            if g_i in used_g or p_i in used_p:
                continue
            used_g.add(g_i)
            used_p.add(p_i)
            matches.append((gt_ids[g_i], pred_ids[p_i], float(iou[g_i, p_i])))

    matched_gt = {m[0] for m in matches}
    matched_pred = {m[1] for m in matches}
    return {
        "matches": matches,
        "tp": len(matches),
        "fp": len([p for p in pred_ids if p not in matched_pred]),
        "fn": len([g for g in gt_ids if g not in matched_gt]),
        "unmatched_gt": [g for g in gt_ids if g not in matched_gt],
        "unmatched_pred": [p for p in pred_ids if p not in matched_pred],
        "n_gt": len(gt_ids),
        "n_pred": len(pred_ids),
    }


def panoptic_quality(gt: np.ndarray, pred: np.ndarray, iou_thresh: float = 0.5) -> dict[str, float]:
    """PQ = DQ x SQ at IoU > 0.5."""
    m = match_instances(gt, pred, iou_thresh)
    tp, fp, fn = m["tp"], m["fp"], m["fn"]
    if tp == 0:
        # No match: PQ and DQ are 0 when either side has instances, undefined when both empty.
        # SQ is mean IoU over MATCHED pairs, so with no matches it is undefined, not zero --
        # reporting 0.0 would misattribute a pure detection failure to boundary quality.
        defined = (m["n_gt"] + m["n_pred"]) > 0
        return {"pq": 0.0 if defined else float("nan"),
                "dq": 0.0 if defined else float("nan"),
                "sq": float("nan"),
                "tp": 0, "fp": fp, "fn": fn, "defined": defined}
    iou_sum = sum(mm[2] for mm in m["matches"])
    dq = tp / (tp + 0.5 * fp + 0.5 * fn)
    sq = iou_sum / tp
    return {"pq": dq * sq, "dq": dq, "sq": sq, "tp": tp, "fp": fp, "fn": fn, "defined": True}


def aggregated_jaccard_index(gt: np.ndarray, pred: np.ndarray) -> float:
    """AJI (Kumar et al. 2017): greedy best-match aggregation of intersection over union."""
    iou, gt_ids, pred_ids = _instance_iou_table(gt, pred)
    if not gt_ids:
        return float("nan")
    if not pred_ids:
        return 0.0

    gt_area = {v: int((gt == v).sum()) for v in gt_ids}
    pred_area = {v: int((pred == v).sum()) for v in pred_ids}

    inter_total = 0
    union_total = 0
    used_pred: set[int] = set()
    for g_i, g_val in enumerate(gt_ids):
        row = iou[g_i]
        if row.size == 0 or row.max() <= 0:
            union_total += gt_area[g_val]
            continue
        p_i = int(np.argmax(row))
        p_val = pred_ids[p_i]
        inter = int(((gt == g_val) & (pred == p_val)).sum())
        inter_total += inter
        union_total += gt_area[g_val] + pred_area[p_val] - inter
        used_pred.add(p_val)

    for p_val in pred_ids:
        if p_val not in used_pred:
            union_total += pred_area[p_val]

    return inter_total / union_total if union_total else float("nan")


def _class_instance_map(inst: np.ndarray, type_map: np.ndarray, class_id: int) -> np.ndarray:
    """Instance map restricted to instances whose majority type equals `class_id`."""
    out = np.zeros_like(inst)
    ids = [int(v) for v in np.unique(inst) if v != 0]
    next_id = 1
    for v in ids:
        mask = inst == v
        vals, counts = np.unique(type_map[mask], return_counts=True)
        # Ignore background pixels when deciding the instance's type.
        keep = vals != 0
        if not keep.any():
            continue
        maj = int(vals[keep][np.argmax(counts[keep])])
        if maj == class_id:
            out[mask] = next_id
            next_id += 1
    return out


def multiclass_pq(
    gt_inst: np.ndarray, gt_type: np.ndarray,
    pred_inst: np.ndarray, pred_type: np.ndarray,
) -> dict[str, Any]:
    """Per-class PQ. Classes absent from both GT and prediction are left undefined (NaN).

    The PanNuke convention averages PQ over classes, not over instances, so a rare class such
    as Dead carries the same weight as Neoplastic.
    """
    per_class: dict[str, dict[str, float]] = {}
    for cid, name in enumerate(PANNUKE_CLASSES, start=1):
        g = _class_instance_map(gt_inst, gt_type, cid)
        p = _class_instance_map(pred_inst, pred_type, cid)
        per_class[name] = panoptic_quality(g, p)
    return per_class


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Equal-width-bin ECE over per-instance phenotype confidences."""
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    if confidences.size == 0:
        return {"ece": float("nan"), "n": 0, "bins": []}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = confidences.size
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if not sel.any():
            bins.append({"lo": lo, "hi": hi, "n": 0, "acc": None, "conf": None})
            continue
        acc = float(correct[sel].mean())
        conf = float(confidences[sel].mean())
        ece += (sel.sum() / n) * abs(acc - conf)
        bins.append({"lo": float(lo), "hi": float(hi), "n": int(sel.sum()), "acc": acc, "conf": conf})
    return {"ece": float(ece), "n": int(n), "bins": bins}


class PhenotypeEvaluator:
    """Accumulates per-patch results and produces the aggregate H1.2 metric block."""

    def __init__(self) -> None:
        self.binary_pq: list[dict[str, float]] = []
        self.per_class_pq: list[dict[str, dict[str, float]]] = []
        self.aji: list[float] = []
        # Matched-pair phenotype confusion, over classes 1..5.
        self.confusion = np.zeros((len(PANNUKE_CLASSES), len(PANNUKE_CLASSES)), dtype=np.int64)
        self.det_tp = 0
        self.det_fp = 0
        self.det_fn = 0
        self.conf_values: list[float] = []
        self.conf_correct: list[bool] = []
        self.n_patches = 0

    def add(
        self,
        gt_inst: np.ndarray, gt_type: np.ndarray,
        pred_inst: np.ndarray, pred_type: np.ndarray,
        pred_info: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.n_patches += 1
        self.binary_pq.append(panoptic_quality(gt_inst, pred_inst))
        self.per_class_pq.append(multiclass_pq(gt_inst, gt_type, pred_inst, pred_type))
        self.aji.append(aggregated_jaccard_index(gt_inst, pred_inst))

        m = match_instances(gt_inst, pred_inst)
        self.det_tp += m["tp"]
        self.det_fp += m["fp"]
        self.det_fn += m["fn"]

        for g_val, p_val, _iou in m["matches"]:
            g_mask = gt_inst == g_val
            vals, counts = np.unique(gt_type[g_mask], return_counts=True)
            keep = vals != 0
            if not keep.any():
                continue
            g_cls = int(vals[keep][np.argmax(counts[keep])])

            p_mask = pred_inst == p_val
            pvals, pcounts = np.unique(pred_type[p_mask], return_counts=True)
            pkeep = pvals != 0
            if not pkeep.any():
                continue
            p_cls = int(pvals[pkeep][np.argmax(pcounts[pkeep])])

            self.confusion[g_cls - 1, p_cls - 1] += 1
            if pred_info is not None and p_val in pred_info:
                self.conf_values.append(float(pred_info[p_val]["confidence"]))
                self.conf_correct.append(g_cls == p_cls)

    def per_patch_pq_defined(self) -> list[list[float]]:
        """Per patch, the PQ of each class that is defined in that patch (GT or pred present)."""
        out: list[list[float]] = []
        for p in self.per_class_pq:
            out.append([p[name]["pq"] for name in PANNUKE_CLASSES if p[name]["defined"]])
        return out

    def summary(self) -> dict[str, Any]:
        def _mean_defined(vals: list[float]) -> float:
            arr = np.asarray([v for v in vals if not np.isnan(v)], dtype=np.float64)
            return float(arr.mean()) if arr.size else float("nan")

        bpq = _mean_defined([d["pq"] for d in self.binary_pq if d["defined"]])
        bdq = _mean_defined([d["dq"] for d in self.binary_pq if d["defined"]])
        # SQ is NaN where a patch had no matched pair; _mean_defined skips those.
        bsq = _mean_defined([d["sq"] for d in self.binary_pq if d["defined"]])

        # --- two mPQ aggregation orderings, reported side by side ---------------------
        # The orderings are NOT equal here: Dead is GT-present in only ~3.6% of fold3 patches,
        # so class-first weights it at a flat 1/5 while patch-first weights it by how often it
        # actually occurs. The literature value we compare against (HoVer-Net mPQ 0.4629) uses
        # patch-first, so that is the primary.
        class_pq: dict[str, float] = {}
        class_n_patches: dict[str, int] = {}
        for name in PANNUKE_CLASSES:
            vals = [p[name]["pq"] for p in self.per_class_pq if p[name]["defined"]]
            class_pq[name] = _mean_defined(vals)
            class_n_patches[name] = len(vals)
        mpq_class_first = _mean_defined(list(class_pq.values()))

        per_patch_means: list[float] = []
        for p in self.per_patch_pq_defined():
            if p:
                per_patch_means.append(float(np.mean(p)))
        mpq_patch_first = float(np.mean(per_patch_means)) if per_patch_means else float("nan")

        n_classes_averaged = int(sum(1 for v in class_pq.values() if not np.isnan(v)))

        def _f1(p: float, r: float) -> float:
            """F1 that is 0.0 when precision or recall is zero, not NaN.

            `if p and r` would treat 0.0 as missing and report NaN, turning a total failure
            into "no result" and propagating NaN into every downstream average.
            """
            if np.isnan(p) or np.isnan(r):
                return float("nan")
            if (p + r) <= 0:
                return 0.0
            return 2 * p * r / (p + r)

        prec = self.det_tp / (self.det_tp + self.det_fp) if (self.det_tp + self.det_fp) else float("nan")
        rec = self.det_tp / (self.det_tp + self.det_fn) if (self.det_tp + self.det_fn) else float("nan")
        f1 = _f1(prec, rec)

        # Per-class classification quality over matched pairs.
        per_class_cls: dict[str, dict[str, float]] = {}
        for i, name in enumerate(PANNUKE_CLASSES):
            tp = int(self.confusion[i, i])
            fp = int(self.confusion[:, i].sum() - tp)
            fn = int(self.confusion[i, :].sum() - tp)
            p = tp / (tp + fp) if (tp + fp) else float("nan")
            r = tp / (tp + fn) if (tp + fn) else float("nan")
            fscore = _f1(p, r) if (tp + fp + fn) else float("nan")
            per_class_cls[name] = {
                "precision": p, "recall": r, "f1": fscore,
                "support_matched": int(self.confusion[i, :].sum()),
            }

        matched_total = int(self.confusion.sum())
        cls_acc = float(np.trace(self.confusion) / matched_total) if matched_total else float("nan")

        # Multi-class detection F1: an instance counts as a hit only if detected AND typed right.
        mc_tp = int(np.trace(self.confusion))
        # Use det_tp, not confusion.sum(): a matched pair that carried no typable pixel is
        # counted in det_tp but never enters the confusion matrix, and subtracting from
        # confusion.sum() would silently drop it from both mc_fp and mc_fn.
        mc_mistyped = self.det_tp - mc_tp
        mc_fp = self.det_fp + mc_mistyped
        mc_fn = self.det_fn + mc_mistyped
        mc_p = mc_tp / (mc_tp + mc_fp) if (mc_tp + mc_fp) else float("nan")
        mc_r = mc_tp / (mc_tp + mc_fn) if (mc_tp + mc_fn) else float("nan")
        mc_f1 = _f1(mc_p, mc_r)

        return {
            "n_patches": self.n_patches,
            "binary_pq": bpq, "binary_dq": bdq, "binary_sq": bsq,
            "mean_aji": _mean_defined(self.aji),
            # `mpq` is the patch-first ordering, matching the published PanNuke metric.
            "mpq": mpq_patch_first,
            "mpq_patch_first": mpq_patch_first,
            "mpq_class_first": mpq_class_first,
            "mpq_aggregation": {
                "primary": "patch_first",
                "patch_first": "mean over classes defined within a patch, then mean over patches (PanNuke convention)",
                "class_first": "mean over patches where a class is defined, then mean over classes (rare-class-weighted)",
                "n_classes_averaged_class_first": n_classes_averaged,
                "n_patches_contributing_per_class": class_n_patches,
            },
            "per_class_pq": class_pq,
            "detection": {"precision": prec, "recall": rec, "f1": f1,
                          "tp": self.det_tp, "fp": self.det_fp, "fn": self.det_fn},
            "multiclass_detection": {"precision": mc_p, "recall": mc_r, "f1": mc_f1,
                                     "tp": mc_tp, "fp": mc_fp, "fn": mc_fn},
            "phenotype_classification": {
                "accuracy_on_matched": cls_acc,
                "per_class": per_class_cls,
                "confusion_matrix": self.confusion.tolist(),
                "confusion_labels": PANNUKE_CLASSES,
            },
            "calibration": expected_calibration_error(
                np.asarray(self.conf_values), np.asarray(self.conf_correct)
            ),
        }
