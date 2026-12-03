"""CLI Runner for Stage 3.1B (H1.1: Stain-Invariant Histopathology Representation).

Supports two strictly separated execution stages:
  --stage validation : Runs P3-102G on train/val (N=114) without opening test (n=27) and freezes config.
  --stage test       : Runs P3-102H once on the held-out test set (n=27) & N=141 cross-stain split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_vision.h1_1_experiment import run_h1_1_locked_test, run_h1_1_validation


def _print_suite_summary(suite: dict, title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"  Clinical reference (eval split): C={suite['clinical_only_reference_eval_split']['c_index']} {suite['clinical_only_reference_eval_split']['ci95']}")
    for arm, r in suite["arms"].items():
        rm = r["representation_and_morphology"]
        ev = r["wsi_only_eval_split"]
        ld = r["cross_stain_light_to_dark"]
        dl = r["cross_stain_dark_to_light"]
        print(
            f"  {arm}: eval C={ev['c_index']:.4f} {ev['ci95']} | "
            f"L->D={ld['c_index']:.4f} D->L={dl['c_index']:.4f} (mean={r['mean_cross_stain_c_index']:.4f}) | "
            f"KS={rm['mean_cross_stain_ks']} W1={rm['mean_cross_stain_w1']} TSS_R2={rm['mean_tss_variance_fraction']} cos={rm['perturbation_cosine_similarity_mean']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage 3.1B H1.1 experiments.")
    parser.add_argument("--stage", choices=["validation", "test", "both"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-retest", action="store_true")
    args = parser.parse_args()

    if args.stage in ("validation", "both"):
        val_rep = run_h1_1_validation(seed=args.seed)
        nf = val_rep["normalization_failures"]
        print(
            f"[P3-102G Validation] Selected arm: {val_rep['frozen_configuration']['selected_arm']} | "
            f"Test untouched: {not val_rep['test_partition_opened']} | "
            f"Failures: M={nf['macenko_failures']}/{nf['total_tiles_processed']}, V={nf['vahadane_failures']}/{nf['total_tiles_processed']}"
        )
        print(f"  Template sensitivity: {val_rep['template_sensitivity_trainval']}")
        _print_suite_summary(val_rep["validation_results"], "VALIDATION RESULTS (N=114, test untouched)")

    if args.stage in ("test", "both"):
        test_rep = run_h1_1_locked_test(seed=args.seed, allow_retest=args.allow_retest)
        nf = test_rep["normalization_failures_full_cohort"]
        gate = test_rep["h1_1_acceptance_gate_evaluation"]
        print(
            f"\n[P3-102H Locked Test] Selected arm: {test_rep['selected_arm_from_validation']} | "
            f"Failures: M={nf['macenko_failures']}/{nf['total_tiles_processed']}, V={nf['vahadane_failures']}/{nf['total_tiles_processed']}"
        )
        _print_suite_summary(test_rep["locked_test_and_full_cross_stain_results"], "LOCKED TEST & CROSS-STAIN RESULTS (N=141)")
        print(f"  H1.1 Gate Evaluation: {gate}")


if __name__ == "__main__":
    main()
