"""Build and persist all Phase 6 (P6.0-P6.5) Causal, Longitudinal MSM, Simulator Audit & OPE Artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_causal.diagnostics import run_p6_causal_benchmark_suite
from athena_rl.simulator_audit import run_simulator_reward_and_support_audit
from athena_rl.uncertainty import run_p6_offline_policy_evaluation

ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    p61, p62 = run_p6_causal_benchmark_suite()
    (ARTIFACTS / "p6_h1_1_causal_target_trial_report.json").write_text(json.dumps(p61, indent=2) + "\n", encoding="utf-8")
    (ARTIFACTS / "p6_h2_1_longitudinal_msm_report.json").write_text(json.dumps(p62, indent=2) + "\n", encoding="utf-8")

    p63 = run_simulator_reward_and_support_audit(n_patients=35, seed=6301)
    (ARTIFACTS / "p6_h3_1_simulator_audit.json").write_text(
        json.dumps(p63.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )

    p64_report, p64_detail = run_p6_offline_policy_evaluation(
        n_train_patients=40,
        n_eval_patients=30,
        seeds=(6401, 6402, 6403),
        cql_steps=600,
    )
    p64_payload = {
        "stage": "6.4-offline-policy-evaluation",
        "ope_report": p64_report.model_dump(mode="json"),
        "details": p64_detail,
    }
    (ARTIFACTS / "p6_h4_1_ope_evaluation.json").write_text(json.dumps(p64_payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "p6_1_verdict": p61["verdict"],
                "p6_1_aipw_error": p61["ground_truth_ate_abs_error"],
                "p6_1_refusal_rate": p61["adversarial_refusal_probes"]["bias_and_positivity_refusal_rate"],
                "p6_1_gdc_status": p61["real_gdc_observational_audit"]["target_trial_report"]["status"],
                "p6_2_verdict": p62["verdict"],
                "p6_2_msm_error": p62["msm_abs_error"],
                "p6_2_naive_error": p62["naive_conditioned_abs_error"],
                "p6_3_dominant_baseline": p63.parameter_sensitivity["dominant_baseline_under_legacy_reward"],
                "p6_3_support_coverage": p63.support_coverage_summary["state_action_coverage_rate"],
                "p6_4_passed_non_degenerate": p64_report.passed_non_degenerate_criteria,
                "p6_4_blockers": p64_report.blocking_reasons,
                "p6_4_mc_vs_comp": [p64_report.monte_carlo_true_return, p64_report.comparator_return],
                "p6_4_ope_estimates": {
                    "IS": p64_report.is_estimate,
                    "WIS": p64_report.wis_estimate,
                    "DR": p64_report.dr_ope_estimate,
                    "FQE": p64_report.fqe_estimate,
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
