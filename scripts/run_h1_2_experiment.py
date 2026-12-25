"""CLI Runner for Stage 3.1C (H1.2: Multi-Class Cell Phenotypes & Compartment Graphs).

Strictly ordered execution stages. Each refuses to run out of order:

  --stage cache      Decode + SHA-256 verify PanNuke folds 1/2/3 into .npy caches.
  --stage train      Train on fold1, select the epoch on fold2. fold3 is never opened.
  --stage freeze     Freeze the locked-test configuration. Must precede --stage test.
  --stage test       ONE locked evaluation on PanNuke fold3. Refuses to re-run.
  --stage stability  TCGA-LUAD cross-tile / cross-stain reproducibility (pixel space only).

Typical full sequence:
  python scripts/run_h1_2_experiment.py --stage cache
  python scripts/run_h1_2_experiment.py --stage train
  python scripts/run_h1_2_experiment.py --stage freeze
  python scripts/run_h1_2_experiment.py --stage test
  python scripts/run_h1_2_experiment.py --stage stability
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_vision.h1_2_experiment import (  # noqa: E402
    TrainConfig,
    freeze_h1_2_config,
    run_h1_2_locked_test,
    train_h1_2,
)
from athena_vision.pannuke_data import PANNUKE_CLASSES, build_fold_cache  # noqa: E402


def _print_metrics(block: dict, title: str) -> None:
    o = block["overall"]
    print(f"\n=== {title} ===")
    print(f"  patches evaluated        : {o['n_patches']}")
    print(f"  mPQ patch-first (PRIMARY) : {o['mpq_patch_first']:.4f}   threshold 0.55")
    print(f"  mPQ class-first (secondary): {o['mpq_class_first']:.4f}  "
          f"({o['mpq_aggregation']['n_classes_averaged_class_first']} classes averaged)")
    print(f"  bPQ  (secondary)          : {o['binary_pq']:.4f}  (DQ {o['binary_dq']:.4f} / SQ {o['binary_sq']:.4f})")
    print(f"  AJI                       : {o['mean_aji']:.4f}")
    print(f"  detection F1              : {o['detection']['f1']:.4f}")
    print(f"  multi-class detection F1  : {o['multiclass_detection']['f1']:.4f}")
    print("  per-class PQ:")
    for c in PANNUKE_CLASSES:
        print(f"     {c:14s} {o['per_class_pq'][c]:.4f}")
    print("  per-class classification (matched instances):")
    for c, v in o["phenotype_classification"]["per_class"].items():
        print(f"     {c:14s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} n={v['support_matched']}")
    print(f"  phenotype accuracy on matched: {o['phenotype_classification']['accuracy_on_matched']:.4f}")
    print(f"  calibration ECE              : {o['calibration']['ece']:.4f}")
    lung = block.get("lung_subset", {})
    if lung.get("n_patches"):
        print(f"  [DIAGNOSTIC] lung subset n={lung['n_patches']}: "
              f"mPQ={lung['mpq']:.4f} bPQ={lung['binary_pq']:.4f} "
              f"mcF1={lung['multiclass_detection']['f1']:.4f}")
        print(f"  {block.get('lung_subset_caveat', '')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Execute Stage 3.1C H1.2 experiments.")
    ap.add_argument("--stage", choices=["cache", "train", "freeze", "test", "stability", "cards"],
                    required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--allow-retest", action="store_true",
                    help="Override the single-locked-evaluation guard. Invalidates the benchmark.")
    ap.add_argument("--max-slides", type=int, default=None)
    args = ap.parse_args()

    if args.stage == "cache":
        for f in (1, 2, 3):
            meta = build_fold_cache(f, verbose=True)
            print(f"  fold{f}: {meta['n_patches']} patches, {meta['retained_instances']} nuclei, "
                  f"{meta['n_lung_patches']} lung patches")

    elif args.stage == "train":
        cfg = TrainConfig(seed=args.seed, epochs=args.epochs,
                          batch_size=args.batch_size, width=args.width)
        rep = train_h1_2(cfg)
        print(f"\n[P3-103 Train] selected epoch {rep['selected_epoch']} "
              f"| fold3 opened: {rep['test_fold3_opened']}")
        _print_metrics(rep["fold2_full_validation"], "FOLD2 VALIDATION (selection split)")

    elif args.stage == "freeze":
        frozen = freeze_h1_2_config()
        print("[P3-103 Freeze] locked-test configuration frozen:")
        print(json.dumps(frozen, indent=2, default=float))

    elif args.stage == "test":
        rep = run_h1_2_locked_test(allow_retest=args.allow_retest)
        _print_metrics(rep["locked_test_fold3"], "LOCKED TEST — PanNuke fold3")
        gate = rep["h1_2_acceptance_gate_evaluation"]
        print("\n=== H1.2 ACCEPTANCE GATE ===")
        for k, v in gate.items():
            if k != "literature_reference":
                print(f"  {k}: {v}")
        print(f"\n  {rep['interpretation_caveat']}")

    elif args.stage == "stability":
        from athena_vision.h1_2_luad_stability import PRIMARY_STABILITY_KEY, run_luad_stability

        rep = run_luad_stability(max_slides=args.max_slides, seed=args.seed)
        print(f"\n=== P3-104 TCGA-LUAD REPRODUCIBILITY (n={rep['n_slides_evaluated']} slides) ===")
        crit = rep["registered_criterion"]
        print(f"  primary metric: {PRIMARY_STABILITY_KEY}")
        print(f"  cross-tile  r = {crit['cross_tile_value']}  (>= 0.85 ? {crit['cross_tile_pass']})")
        print(f"  cross-stain r = {crit['cross_stain_value']}  (>= 0.80 ? {crit['cross_stain_pass']})")
        print("\n  per-descriptor cross-tile Pearson r:")
        for k, v in rep["cross_tile_reproducibility"].items():
            print(f"     {k:36s} {v.get('pearson_r')}")
        probe = rep.get("acquisition_readout_probe", {})
        if probe.get("status") == "OK":
            print(f"\n  acquisition readout: AUC {probe['cv_auc_from_h1_2_phenotype_features']:.4f} "
                  f"vs H1.1 baseline {probe['h1_1_heuristic_feature_baseline_auc']} "
                  f"(improved: {probe['improved_over_h1_1']})")
        print(f"\n  {rep['caveat']}")

    elif args.stage == "cards":
        from athena_vision.h1_2_cards import (
            build_h1_2_experiment_card,
            build_h1_2_model_card,
            emit_h1_2_run_manifest,
        )

        mc = build_h1_2_model_card()
        build_h1_2_experiment_card()
        man = emit_h1_2_run_manifest()
        print("[P3-103 Cards] written:")
        print("  artifacts/h1_2_model_card.json")
        print("  artifacts/h1_2_experiment_card.json")
        print(f"  artifacts/run_manifests/{man['run_id']}.json")
        ev = mc["evaluation"]
        print(f"\n  verdict={ev['verdict']} {ev['primary_metric']}={ev['primary_value_locked_test']:.4f} "
              f"(threshold {ev['registered_threshold']})")


if __name__ == "__main__":
    main()
