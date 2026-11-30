"""Scientific Biophysical, Conformal Calibration, and RL Tests for ATHENA."""

from __future__ import annotations

import numpy as np
from athena_contracts import BiophysicalParameters
from athena_core import NonExchangeableConformalCalibrator
from athena_rl import OfflineConservativeQLearningAgent, compute_adaptive_therapy_reward
from athena_simulation import hill_kill_rate, simulate_mechanistic_trajectory


def test_lotka_volterra_pkpd_limiting_cases_and_non_negativity() -> None:
    params = BiophysicalParameters(
        r_S=0.036,
        r_R=0.022,
        d_S=0.010,
        d_R=0.008,
        alpha=0.70,
        beta=1.40,
        K=150.0,
        R0_fraction=0.10,
        E_max=0.090,
    )
    # 1. Zero-drug limiting case: C_cent and C_peri must stay exactly 0.0, tumor grows toward K
    sim_no_drug = simulate_mechanistic_trajectory(
        initial_volume_cm3=30.0,
        params=params,
        horizon_days=90,
        dose_schedule_fn=lambda _t, _s, _r, _v0: 0.0,
    )
    for pt in sim_no_drug["trajectory"]:
        assert pt.c_cent == 0.0
        assert pt.c_peri == 0.0
        assert pt.sensitive_burden >= 0.0
        assert pt.resistant_burden >= 0.0
        assert pt.total_burden <= params.K * 1.05
    assert sim_no_drug["final_volume"] > 30.0

    # 2. Continuous MTD case: suppresses sensitive clone, increases resistant fraction R(t)/[S(t)+R(t)]
    sim_mtd = simulate_mechanistic_trajectory(
        initial_volume_cm3=30.0,
        params=params,
        horizon_days=120,
        dose_schedule_fn=lambda _t, _s, _r, _v0: 1.0,
    )
    assert sim_mtd["final_resistant_fraction"] > params.R0_fraction
    assert hill_kill_rate(0.0, params) == 0.0
    assert np.isclose(hill_kill_rate(params.EC_50, params), params.E_max * 0.5, atol=1e-9)


def test_non_exchangeable_conformal_prediction_coverage() -> None:
    rng = np.random.default_rng(42)
    y_cal = rng.uniform(0.5, 1.4, size=200)
    noise_cal = rng.normal(0.0, 0.08, size=200)
    pred_cal = y_cal + noise_cal
    q_lo_cal = pred_cal - 0.05
    q_hi_cal = pred_cal + 0.05
    times_cal = np.linspace(10.0, 300.0, 200)

    calibrator = NonExchangeableConformalCalibrator(alpha=0.10)
    calibrator.fit_calibration(y_cal, q_lo_cal, q_hi_cal, times_cal)

    y_test = rng.uniform(0.5, 1.4, size=200)
    noise_test = rng.normal(0.0, 0.08, size=200)
    pred_test = y_test + noise_test
    q_lo_test = pred_test - 0.05
    q_hi_test = pred_test + 0.05
    cov, width = calibrator.empirical_coverage(y_test, q_lo_test, q_hi_test)
    assert cov >= 0.87
    assert width > 0.0


def test_killer_experiment_divergent_policy_for_resistance() -> None:
    agent = OfflineConservativeQLearningAgent(seed=42)
    rec_low_r = agent.recommend_action(burden_ratio=1.0, resistant_fraction=0.05, immune_infiltration=0.22)
    rec_high_r = agent.recommend_action(burden_ratio=1.0, resistant_fraction=0.38, immune_infiltration=0.12)
    # High resistant fraction must recommend a lower dose / pause to preserve competitive suppression by sensitive cells
    assert rec_high_r["recommended_dose_intensity"] < rec_low_r["recommended_dose_intensity"]

    # Quadratic resistance penalty check
    r_low = compute_adaptive_therapy_reward(1.0, 1.0, rho_r=0.05, toxicity=0.1, action_dose=0.5, prev_action_dose=0.5)
    r_high = compute_adaptive_therapy_reward(1.0, 1.0, rho_r=0.45, toxicity=0.1, action_dose=0.5, prev_action_dose=0.5)
    assert r_low > r_high
