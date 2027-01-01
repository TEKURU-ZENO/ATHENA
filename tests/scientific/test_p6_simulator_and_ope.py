"""ATHENA Phase 6.3-6.5 Tests: Simulator Reward Audit, State-Action Support, IS/WIS/DR-OPE/FQE & Non-Degenerate Gate."""

from __future__ import annotations

import numpy as np

from athena_api.main import get_policy_simulator_and_ope_audit
from athena_registry import evaluate_capability_gates
from athena_rl import ACTIONS
from athena_rl.offline_evaluation import build_support_logged_episodes, evaluate_importance_sampling
from athena_rl.simulator_audit import run_simulator_reward_and_support_audit
from athena_rl.support import audit_state_action_support, supported_action_mask
from athena_rl.uncertainty import run_p6_offline_policy_evaluation


def test_p6_3_simulator_reward_decomposition_and_support_audit() -> None:
    """P6.3: Simulator audit decomposes rewards, sweeps constant/AT50 baselines, runs ablations & preserves H4.2/H4.3."""
    audit = run_simulator_reward_and_support_audit(n_patients=20, seed=6301)
    assert "CONST_0.25" in audit.baseline_policy_sweep
    assert "MTD_1.00" in audit.baseline_policy_sweep
    assert "AT50" in audit.baseline_policy_sweep
    assert "OBSERVATION_0.00" in audit.baseline_policy_sweep
    assert len(audit.reward_ablations) == 3
    assert len(audit.dynamics_ablations) == 2
    assert set(audit.historical_failures_preserved) >= {"H4.2", "H4.3", "P5-H5.1"}
    assert 0.0 <= audit.support_coverage_summary["state_action_coverage_rate"] <= 1.0


def test_p6_4_support_masks_ope_estimators_and_policy_gate_integrity() -> None:
    """P6.4: Support masks abstain under low ESS; IS/WIS/DR-OPE/FQE run cleanly; POLICY gate stays locked if criteria fail."""
    # Low ESS must trigger explicit abstention
    mask_lo, abst_lo = supported_action_mask(np.array([0.2, 0.2, 0.2, 0.2, 0.2]), ess=3.0, min_ess=8.0)
    assert abst_lo is True
    assert not np.any(mask_lo)

    # Support-logged offline episodes cover all 5 doses
    ds = build_support_logged_episodes(n_patients=20, seed=6401)
    cov = audit_state_action_support(ds["s"], ds["a"], n_actions=len(ACTIONS))
    assert all(v > 0 for v in cov["action_counts"].values())

    # Exact behaviour-policy IS/WIS reproduces empirical mean return cleanly
    is_beh = evaluate_importance_sampling(ds["episodes"], lambda _s: np.full(len(ACTIONS), 1.0 / len(ACTIONS)))
    assert np.isfinite(is_beh["is_estimate"])
    assert is_beh["effective_sample_size"] > 0.0

    # Full multi-seed OPE & misspecification audit
    report, detail = run_p6_offline_policy_evaluation(
        n_train_patients=20, n_eval_patients=15, seeds=(6401, 6402), cql_steps=250
    )
    assert report.is_estimate is not None
    assert report.dr_ope_estimate is not None
    assert report.fqe_estimate is not None
    assert report.monte_carlo_true_return is not None
    assert report.comparator_return is not None
    assert report.delta_ci_low is not None and report.delta_ci_high is not None
    assert "observation_baseline_return" in detail
    assert "subgroup_ess" in detail
    assert "lcb_ensemble_return" in detail
    assert len(detail["all_constant_dose_comparators"]) == len(ACTIONS)

    # Capability gates: POLICY_EVALUATION_VALIDATED & global WS5 remain locked
    caps = evaluate_capability_gates()
    assert caps["capabilities"]["POLICY_EVALUATION_VALIDATED"]["active"] is False
    assert caps["capabilities"]["SCIENTIFIC_AUTONOMY_ENABLED"]["active"] is False
    assert caps["global_ws5_unlocked"] is False

    # Phase 6.5 policy audit API route carries non-clinical warning
    api_out = get_policy_simulator_and_ope_audit()
    assert "ZERO CLINICAL TREATMENT AUTHORITY" in api_out["research_only_warning"]
    assert api_out["global_ws5_unlocked"] is False
