"""CLI Runner for ATHENA Phase 2.2 Reproducibility Freeze Benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_experiments import run_full_phase2_benchmark


def main() -> None:
    print("Executing ATHENA Phase 2.2 Reproducibility Freeze Benchmark...")
    r = run_full_phase2_benchmark(seed=42)

    print("\n=== MANIFEST & CROSSWALK RECONCILIATION ===")
    fz = r["reproducibility_freeze"]
    print("All hashes verified:", fz["manifest_integrity"]["all_verified"],
          "| Sources:", fz["manifest_integrity"]["n_verified"], "/", fz["manifest_integrity"]["n_sources"],
          "| Crosswalk reconciles:", fz["crosswalk_reconciliation"]["reconciles_raw_equals_included_plus_excluded"])

    print("\n=== COHORT SUMMARY & MISSINGNESS ===")
    print("Cohorts:", r["cohort_summary"]["cohorts"], "| Profiled:", r["cohort_summary"]["profiled_omics_patients"], "| Real WSI matched:", r["cohort_summary"]["real_wsi_matched_patients"])

    print("\n=== FULL LUAD SURVIVAL ABLATION (5-FOLD PATIENT CV, OBSERVED OS) ===")
    for m in r["survival_benchmarks_full_luad"]:
        print(f"  {m['tier_id']:<10} | {m['tier_name']:<46} | OOF C: {m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']} | Uno: {m['uno_c_index']} | IBS: {m['integrated_brier_score']} (KM: {m['integrated_brier_km_null']}) | iAUC: {m['iauc']}")

    print("\n=== PAIRED BOOTSTRAP ΔC-INDEX COMPARISONS ===")
    for name, diff in r["statistical_verification"]["paired_bootstrap_c_index_differences"].items():
        print(f"  {name:<36} | ΔC = {diff['observed_difference']:+.4f} {diff['bootstrap_ci95']} | p = {diff['p_value_two_sided']:.4f}")

    print("\n=== PROPORTIONAL HAZARDS DIAGNOSTIC (SCHOENFELD) ===")
    for name, ph in r["statistical_verification"]["proportional_hazards_diagnostics"].items():
        print(f"  {name}: violations={ph['n_violations_at_p05']}/{ph['n_covariates_checked']}, PH supported={ph['proportional_hazards_supported']}")

    print("\n=== COHORT SENSITIVITY (5-SEED CV & STAGE STRATA) ===")
    print("  5-seed OOF C:", json.dumps(r["cohort_sensitivity_analysis"]["multi_seed_5fold_cv_stability"]))

    print("\n=== MATCHED REAL-WSI SUB-COHORT (N=47, GENUINE H&E PIXELS + DELAUNAY GRAPH) ===")
    for m in r["survival_benchmarks_matched_real_wsi"]["tiers"]:
        print(f"  {m['tier_id']:<14} | {m['tier_name']:<52} | OOF C: {m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']} | Uno: {m['uno_c_index']} | iAUC: {m['iauc']}")

    print("\n=== HISTOPATHOLOGY VALIDATION (MONUSEG 2018 + 3-TILE VARIATION) ===")
    mono = r["histopathology_validation"]["monuseg_2018_benchmark"]
    if mono.get("available"):
        print("  MoNuSeg Raw Otsu+Watershed (14 slides, 6697 GT nuclei):", json.dumps(mono["raw_otsu_watershed_summary"]))
    ts = r["histopathology_validation"]["tcga_luad_tile_sampling_and_stain_variation"]
    print("  Within-slide median CV:", ts["within_slide_median_cv"], "| 1-tile vs 3-tile r:", ts["single_tile_vs_3tile_mean_pearson_r"])

    print("\n=== SIMULATOR-TRAINED MULTI-SEED RL & PRIOR SENSITIVITY ===")
    ms = r["simulator_rl_benchmark"]["multi_seed_stability_and_uncertainty"]
    print("  Multi-seed summary:", json.dumps(ms["summary"], indent=2))
    print("  Matched paired TTP diffs:", json.dumps(ms["matched_paired_ttp_comparisons"], indent=2))
    print("  Policy uncertainty:", json.dumps(ms["policy_uncertainty"], indent=2))
    print("  Prior sensitivity:", json.dumps(r["simulator_rl_benchmark"]["prior_distribution_sensitivity"]["regimes"], indent=2))


if __name__ == "__main__":
    main()
