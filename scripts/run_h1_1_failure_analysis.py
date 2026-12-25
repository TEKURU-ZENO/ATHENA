"""CLI Runner for Stage 3.1B closeout (P3-102I: H1.1 failure analysis).

Explanatory diagnostics over existing Stage 3.1B artifacts. This does NOT re-open the H1.1
locked test, re-tune any arm, or change the registered FAILED status.

  python scripts/run_h1_1_failure_analysis.py
  python scripts/run_h1_1_failure_analysis.py --repeats 500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_vision.h1_1_failure_analysis import run_failure_analysis  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="H1.1 failure analysis (P3-102I).")
    ap.add_argument("--repeats", type=int, default=200,
                    help="Random repartitions for the D6 partition-stability study.")
    ap.add_argument("--json", action="store_true", help="Dump the full report to stdout.")
    args = ap.parse_args()

    rep = run_failure_analysis(n_repeats=args.repeats)

    if args.json:
        print(json.dumps(rep, indent=2, default=str))
        return

    print("\n=== H1.1 FAILURE ANALYSIS (status remains FAILED, immutable) ===")

    d1 = rep["D1_confounding_structure"]
    print("\nD1 what the hematoxylin split separates")
    if "hematoxylin_by_preparation" in d1:
        b = d1["hematoxylin_by_preparation"]
        print(f"  by preparation : eta^2={b['eta_squared']:.4f} p={b['kruskal_p']:.4f}")
    if "hematoxylin_by_tss" in d1:
        b = d1["hematoxylin_by_tss"]
        print(f"  by source site : eta^2={b['eta_squared']:.4f} p={b['kruskal_p']:.4f} "
              f"({b['n_sites_with_ge3_patients']} sites)")
    if "stain_batch_vs_stage" in d1:
        print(f"  split x stage  : chi2 p={d1['stain_batch_vs_stage']['chi2_p']:.4f}")

    d2 = rep["D2_domain_predictability"]
    if "predict_preparation_from_morphology" in d2:
        b = d2["predict_preparation_from_morphology"]
        print("\nD2 acquisition recoverable from morphology features")
        print(f"  preparation AUC={b['cv_auc']:.4f} vs null {b['permutation_null_mean_auc']:.4f} "
              f"(p={b['permutation_null_p']:.4f})")
    if "predict_site_multiclass" in d2:
        b = d2["predict_site_multiclass"]
        print(f"  site balanced-acc={b['cv_balanced_accuracy']:.4f} "
              f"vs chance {b['chance_balanced_accuracy']:.4f} ({b['ratio_over_chance']:.2f}x)")

    d4 = rep["D4_normalization_perturbation"]
    if "macenko" in d4:
        print(f"\nD4 does normalization alter segmentation? (n={d4['n_tiles_compared']} tiles)")
        for view in ("macenko", "vahadane"):
            nc = d4[view]["nucleus_count"]
            ar = d4[view]["median_area_px"]
            print(f"  {view:10s} count {nc['mean_abs_relative_change']*100:.2f}% (p={nc['wilcoxon_p']:.2e}) | "
                  f"area {ar['mean_abs_relative_change']*100:.2f}% (p={ar['wilcoxon_p']:.2e})")

    d5 = rep["D5_normalization_failures"]
    if "failures_by_preparation" in d5:
        print("\nD5 normalization failure distribution")
        print(f"  by preparation: {d5['failures_by_preparation']}")
        print(f"  cohort baseline: {d5.get('cohort_preparation_baseline_fraction')}")

    d6 = rep["D6_partition_stability"]
    if "random_repartition" in d6:
        r = d6["random_repartition"]
        print("\nD6 is the cross-stain number distinguishable from partition noise?")
        print(f"  observed mean C      : {d6['observed_mean_cross_c']:.4f}")
        print(f"  random repartitions  : mean {r['mean_c']:.4f} sd {r['sd_c']:.4f} "
              f"[p05 {r['p05']:.4f}, p95 {r['p95']:.4f}]")
        print(f"  observed percentile  : {d6['observed_percentile_within_random']:.3f}")

    print("\nFull report: artifacts/h1_1_failure_analysis.json")
    print("Narrative:   docs/H1_1_FAILURE_ANALYSIS.md")


if __name__ == "__main__":
    main()
