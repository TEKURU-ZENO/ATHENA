"""CLI Runner for ATHENA Phase 2.3 Evaluation Hardening & Reproducibility Suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_experiments import run_full_phase2_benchmark


def main() -> None:
    print("Executing ATHENA Phase 2.3 Evaluation Hardening Benchmark...")
    r = run_full_phase2_benchmark(seed=42)

    print("\n=== MANIFEST & CROSSWALK RECONCILIATION ===")
    fz = r["reproducibility_freeze"]
    print("All hashes verified:", fz["manifest_integrity"]["all_verified"],
          "| Sources:", fz["manifest_integrity"]["n_verified"], "/", fz["manifest_integrity"]["n_sources"],
          "| Crosswalk reconciles:", fz["crosswalk_reconciliation"]["reconciles_raw_equals_included_plus_excluded"])

    print("\n=== FULL LUAD SURVIVAL ABLATION (STAGE-ONLY vs CLINICAL vs OMICS vs FUSION) ===")
    for m in r["survival_benchmarks_full_luad"]:
        print(f"  {m['tier_id']:<14} | {m['tier_name']:<46} | OOF C: {m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']} | Uno: {m['uno_c_index']} | IBS: {m['integrated_brier_score']} (KM: {m['integrated_brier_km_null']}) | iAUC: {m['iauc']} {m['iauc_ci95']}")

    print("\n=== PAIRED BOOTSTRAP ΔC-INDEX & ΔIBS COMPARISONS ===")
    for name, diff in r["statistical_verification"]["paired_bootstrap_c_index_differences"].items():
        print(f"  {name:<36} | ΔC = {diff['observed_difference']:+.4f} {diff['bootstrap_ci95']} | p = {diff['p_value_two_sided']:.4f}")
    for name, diff in r["statistical_verification"]["paired_bootstrap_ibs_differences"].items():
        print(f"  {name:<36} | ΔIBS = {diff['observed_difference']:+.4f} {diff['bootstrap_ci95']} | p = {diff['p_value_two_sided']:.4f}")

    print("\n=== LANDMARK CALIBRATION (1Y / 2Y / 3Y) — FULL COHORT & STAGE STRATA ===")
    for m_name, cal in r["statistical_verification"]["landmark_calibration_full_luad"].items():
        slopes = {k: (v.get("calibration_intercept"), v.get("calibration_slope")) for k, v in cal.items() if v.get("available")}
        print(f"  {m_name:<15} (intercept, slope): {slopes}")

    print("\n=== EXTERNAL CROSS-COHORT & INDEPENDENT ONCOSG-LUAD VALIDATION ===")
    if "independent_oncosg_luad_2020" in r["external_cross_cohort_generalization"]:
        onco = r["external_cross_cohort_generalization"]["independent_oncosg_luad_2020"]
        for k in ("stage_only", "clinical", "omics", "combined"):
            d = onco[k]
            print(f"  OncoSG {k:<10}: C={d['c_index']:.3f} {d['ci95']} | Uno={d['uno_c_index']} | IBS={d['integrated_brier_score']} (KM: {d['integrated_brier_km_null']}) | iAUC={d['iauc']}")

    print("\n=== HISTOPATHOLOGY VALIDATION (MONUSEG: OTSU vs TINY-UNET + GT GRAPH AGREEMENT) ===")
    mono = r["histopathology_validation"]["monuseg_2018_benchmark"]
    if mono.get("available"):
        print("  MoNuSeg Raw Otsu+WS:", {k: mono["raw_otsu_watershed_summary"][k] for k in ("precision_mean", "recall_mean", "f1_mean", "pq_mean", "aji_mean", "total_pred_nuclei")})
        if mono.get("learned_tiny_unet_summary"):
            print("  MoNuSeg TinyUNet   :", {k: mono["learned_tiny_unet_summary"][k] for k in ("precision_mean", "recall_mean", "f1_mean", "pq_mean", "aji_mean", "total_pred_nuclei")})
    if r["survival_benchmarks_matched_real_wsi"].get("learned_unet_wsi_tiers"):
        print("  TCGA-LUAD WSI UNet :", [(m["tier_id"], m["c_index_pooled_oof"], m["c_index_pooled_ci95"]) for m in r["survival_benchmarks_matched_real_wsi"]["learned_unet_wsi_tiers"]])

    print("\n=== FINITE-HORIZON SIMULATOR-TRAINED RL (5 SEEDS + FQE AUDIT) ===")
    ms = r["simulator_rl_benchmark"]["multi_seed_stability_and_uncertainty"]
    print("  Summary:", json.dumps(ms["summary"], indent=2))
    print("  FQE Seed0:", json.dumps(r["simulator_rl_benchmark"]["fqe_off_policy_evaluation"], indent=2))
    print("  Model/Experiment cards written -> artifacts/model_card.json, artifacts/experiment_card.json")


if __name__ == "__main__":
    main()
