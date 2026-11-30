"""CLI Runner for ATHENA Real-World External Cohort Audit & L0-L6 Ablation Suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))

from athena_experiments import run_full_ablation_and_validation_suite


def main() -> None:
    print("Executing ATHENA Real-World External Cohort Harmonization & L0-L6 Ablation Suite...")
    report = run_full_ablation_and_validation_suite(seed=42)
    print("\n=== COHORT AUDIT (ZERO LEAKAGE) ===")
    print(json.dumps(report["cohort_audit"], indent=2))
    print("\n=== L0-L6 SCIENTIFIC ABLATION LADDER (HELD-OUT TEST SET) ===")
    for row in report["ablation_ladder"]:
        print(
            f"  {row['tier_id']} | {row['tier_name']:<38} | "
            f"C-Index: {row['survival_c_index']:.3f} ± {row['survival_c_index_std']:.3f} | "
            f"AUROC: {row['high_risk_auroc']:.3f} | "
            f"MAE: {row['trajectory_mae_pct']:.2f}% | "
            f"CQR-90 Cov: {row['cqr_empirical_coverage_90']:.3f} | "
            f"TTP Gain: {row['policy_ttp_gain_vs_mtd']:.2f}x"
        )
    print("\n=== FLAGSHIP KILLER EXPERIMENT (40 cm^3 Burden: 5% vs 35% Resistance) ===")
    print(json.dumps(report["killer_experiment"], indent=2))
    print("\n=== ROBUSTNESS & EXTERNAL GENERALIZATION ===")
    print(json.dumps(report["robustness_and_generalization"], indent=2))


if __name__ == "__main__":
    main()
