"""CLI Runner for ATHENA Benchmarks under Mandatory Phase 3.0 Hypothesis Registration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_experiments import run_full_phase2_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a registered ATHENA benchmark.")
    parser.add_argument(
        "--hypothesis-id",
        default="BASELINE-V2.4",
        help="Registered hypothesis ID from configs/hypotheses/ (required; unregistered runs fail).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-wsi-rebuild", action="store_true")
    args = parser.parse_args()

    print(f"Executing ATHENA benchmark under registered hypothesis '{args.hypothesis_id}'...")
    r = run_full_phase2_benchmark(
        seed=args.seed,
        rebuild_wsi_features=not args.skip_wsi_rebuild,
        hypothesis_id=args.hypothesis_id,
    )
    if "governance_run_manifest" in r:
        gm = r["governance_run_manifest"]
        print(f"Run Manifest: {gm['run_id']} | Commit: {gm['code_commit_sha'][:8]} | WS5 Gate: {gm['ws5_gate_status']}")

    print("\n=== MANIFEST & CROSSWALK RECONCILIATION ===")
    fz = r["reproducibility_freeze"]
    print("All hashes verified:", fz["manifest_integrity"]["all_verified"],
          "| Sources:", fz["manifest_integrity"]["n_verified"], "/", fz["manifest_integrity"]["n_sources"],
          "| Full-res WSI tiles:", fz["manifest_integrity"]["wsi_fullres_tiles_check"]["verified_on_disk"])

    print("\n=== FULL LUAD 2x2 CALIBRATION & IBS CONFOUNDER ABLATION ===")
    for m in r["survival_benchmarks_full_luad"]:
        print(f"  {m['tier_id']:<20} | {m['tier_name']:<46} | OOF C: {m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']} | IBS: {m['integrated_brier_score']} (KM: {m['integrated_brier_km_null']})")

    print("\n=== PAIRED BOOTSTRAP ΔIBS CONFOUNDER TESTS ===")
    for name, diff in r["statistical_verification"]["paired_bootstrap_ibs_differences"].items():
        print(f"  {name:<42} | ΔIBS = {diff['observed_difference']:+.4f} {diff['bootstrap_ci95']} | p = {diff['p_value_two_sided']:.4f}")

    print("\n=== DUAL INDEPENDENT EXTERNAL COHORT VALIDATION (ONCOSG + MSKCC) ===")
    for key in ("independent_oncosg_luad_2020", "independent_mskcc_luad_2020"):
        if key in r["external_cross_cohort_generalization"]:
            ext = r["external_cross_cohort_generalization"][key]
            print(f"  [{ext['cohort_name']}]")
            for mname in ("stage_only", "clinical", "clinical_nll_penalty", "omics", "combined_concat", "combined_late_fusion"):
                d = ext[mname]
                print(f"    {mname:<22}: C={d['c_index']:.3f} {d['ci95']} | Uno={d['uno_c_index']} | IBS={d['integrated_brier_score']} (KM: {d['integrated_brier_km_null']})")
            print("    Paired ΔC:", {k: (v["observed_difference"], v["p_value_two_sided"]) for k, v in ext["paired_c_index_differences"].items()})
            print("    Paired ΔIBS:", {k: (v["observed_difference"], v["p_value_two_sided"]) for k, v in ext["paired_ibs_differences"].items()})

    print("\n=== EXPANDED WSI SUB-COHORT (6 TILES/SLIDE + 3-vs-6 TILE & STAIN SHIFT) ===")
    wsi_sec = r["survival_benchmarks_matched_real_wsi"]
    for m in wsi_sec["tiers"] + wsi_sec["three_tile_subsample_tiers"] + wsi_sec["learned_unet_wsi_tiers"]:
        print(f"  {m['tier_id']:<20} (n={m['n_patients']}, ev={m['n_events']}): OOF C={m['c_index_pooled_oof']:.3f} {m['c_index_pooled_ci95']} | IBS={m['integrated_brier_score']}")
    print("  Stain-batch shift:", {k: (v["c_index"], v["n_test"]) for k, v in wsi_sec["stain_batch_transfer_sensitivity"].items() if isinstance(v, dict)})

    print("\n=== SIMULATOR-TRAINED RL STABILITY, ENSEMBLE & FQE SUPPORT AUDIT ===")
    ms = r["simulator_rl_benchmark"]["multi_seed_stability_and_uncertainty"]
    print("  5-seed summary:", json.dumps({k: {"ttp": (v["ttp_mean_across_seeds"], v["ttp_sd_across_seeds"]), "fqe_mae": (v["fqe_mae_mean"], v["fqe_mae_sd"])} for k, v in ms["summary"].items()}))
    print("  Ensemble-5:", json.dumps(ms["ensemble5_policy_eval"]))
    print("  Policy uncertainty:", json.dumps(ms["policy_uncertainty"]))
    print("  FQE support audit:", json.dumps(ms["fqe_behavior_support_audit"]))
    print("  alpha_cql ablation:", json.dumps(ms["alpha_cql_ablation"]))


if __name__ == "__main__":
    main()
