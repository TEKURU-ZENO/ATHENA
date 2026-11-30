"""CLI Runner for ATHENA Phase 2 Remediated Benchmarks (Real LUAD Survival + Simulator RL Audit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_experiments import run_full_phase2_benchmark


def main() -> None:
    print("Executing ATHENA Phase 2 Remediated Scientific Benchmark...")
    r = run_full_phase2_benchmark(seed=42)

    print("\n=== COHORT SUMMARY & MISSINGNESS ===")
    print("Cohorts:", r["cohort_summary"]["cohorts"], "| Profiled:", r["cohort_summary"]["profiled_omics_patients"], "| Real WSI matched:", r["cohort_summary"]["real_wsi_matched_patients"])

    print("\n=== FULL LUAD SURVIVAL ABLATION (5-FOLD PATIENT CV, OBSERVED OS) ===")
    for m in r["survival_benchmarks_full_luad"]:
        print(f"  {m['tier_id']:<12} | {m['tier_name']:<48} | CV: {m['c_index_mean']:.3f} ± {m['c_index_sd']:.3f} | OOF: {m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']}")

    print("\n=== PER-COHORT SURVIVAL (TCGA-LUAD vs CPTAC-LUAD) ===")
    for m in r["survival_benchmarks_per_cohort"]:
        print(f"  {m['tier_id']:<15} | {m['tier_name']:<38} | CV: {m['c_index_mean']:.3f} ± {m['c_index_sd']:.3f} | OOF: {m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']}")

    print("\n=== MATCHED REAL-WSI SUB-COHORT (N=47, GENUINE H&E PIXELS + DELAUNAY GRAPH) ===")
    for m in r["survival_benchmarks_matched_real_wsi"]["tiers"]:
        print(f"  {m['tier_id']:<14} | {m['tier_name']:<52} | CV: {m['c_index_mean']:.3f} ± {m['c_index_sd']:.3f} | OOF: {m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']}")
    print("  L4 Modality Dropout:", r["survival_benchmarks_matched_real_wsi"]["l4_modality_dropout_ablation"])

    print("\n=== EXTERNAL CROSS-COHORT GENERALIZATION ===")
    print(json.dumps(r["external_cross_cohort_generalization"], indent=2))

    print("\n=== MECHANISTIC IDENTIFIABILITY (SVD CONDITION NUMBER) ===")
    svd = r["mechanistic_identifiability_audit"]["svd_diagnostic"]
    print(f"  Condition number: {svd['condition_number']:.1f} | Singular values: {svd['singular_values']}")

    print("\n=== SIMULATOR-TRAINED RL & FQE AUDIT (EXPLICITLY SIMULATOR_TRAINED) ===")
    print("  Policies:", json.dumps(r["simulator_rl_benchmark"]["policy_comparison"], indent=2))
    print("  FQE Audit:", json.dumps(r["simulator_rl_benchmark"]["fqe_off_policy_evaluation"], indent=2))
    print("  Killer Exp:", json.dumps(r["simulator_rl_benchmark"]["killer_experiment"], indent=2))


if __name__ == "__main__":
    main()
