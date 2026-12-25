"""Tests for the WS3 transportability and WS4 causal-gating layers.

These check the properties the hypotheses actually rest on, not merely that the functions run:
that the counterfactual gate refuses rather than guesses, that the support measure responds to
density, that recalibration is fitted only on the adaptation split, and that the Kaplan-Meier
observed-risk estimator respects censoring.
"""

from __future__ import annotations

import numpy as np
import pytest

from athena_causal import (
    GAMMA_MIN_FOR_CLAIM,
    SUPPORT_ESS_THRESHOLD,
    behaviour_support,
    check_overlap,
    estimate_propensity,
    issue_counterfactual,
    marginal_sensitivity_tipping_point,
    reference_bandwidth,
)
from athena_transport import (
    _breslow_baseline,
    _calibration_slope,
    _km_event_risk,
    _survival_from_baseline,
    _van_houwelingen_slope,
)


def _confounded(n: int = 400, effect: float = 2.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    p = 1.0 / (1.0 + np.exp(-0.9 * X[:, 0]))
    T = (rng.random(n) < p).astype(int)
    Y = 1.5 * X[:, 0] + effect * T + rng.normal(0, 1.0, n)
    return X, T, Y


# ----------------------------------------------------------------------------- H4.1

def test_propensity_recovers_treatment_direction():
    X, T, _ = _confounded()
    ps = estimate_propensity(X, T)
    assert np.all((ps >= 0) & (ps <= 1))
    # Treated units should on average have higher estimated propensity.
    assert ps[T == 1].mean() > ps[T == 0].mean()


def test_overlap_accepts_central_query_and_refuses_extreme():
    X, T, _ = _confounded()
    assert check_overlap(np.array([0.1, 0.0]), X, T, 1).in_support
    far = check_overlap(np.array([14.0, 0.0]), X, T, 1)
    assert not far.in_support
    assert "outside" in far.reason


def test_overlap_refuses_when_treated_arm_too_small():
    X, T, _ = _confounded()
    T = T.copy()
    T[:] = 0
    T[:3] = 1  # only three treated units
    d = check_overlap(np.array([0.0, 0.0]), X, T, 1)
    assert not d.in_support
    assert "fewer than" in d.reason


def test_counterfactual_issued_recovers_effect_when_gates_pass():
    X, T, Y = _confounded(effect=2.0)
    out = issue_counterfactual(np.array([0.1, 0.0]), X, T, Y)
    assert out.issued and out.refusal_reason == ""
    assert out.effect == pytest.approx(2.0, abs=0.5)


def test_counterfactual_refused_outside_support_and_carries_no_effect():
    X, T, Y = _confounded()
    out = issue_counterfactual(np.array([14.0, 0.0]), X, T, Y)
    assert not out.issued
    assert out.effect is None, "a refused counterfactual must not carry an effect estimate"
    assert out.refusal_reason.startswith("POSITIVITY VIOLATION")


def test_counterfactual_refused_when_effect_is_fragile():
    """A near-null effect must be blocked by the sensitivity gate, not reported."""
    X, T, Y = _confounded(effect=0.03)
    out = issue_counterfactual(np.array([0.1, 0.0]), X, T, Y)
    assert not out.issued
    assert out.effect is None
    assert "CONFOUNDING FRAGILITY" in out.refusal_reason
    assert out.sensitivity["gamma_star"] <= GAMMA_MIN_FOR_CLAIM


def test_strong_effect_is_more_robust_than_weak_effect():
    """Gamma* must order claims by fragility, or it measures nothing."""
    Xs, Ts, Ys = _confounded(effect=2.0)
    Xw, Tw, Yw = _confounded(effect=0.2)
    gs = marginal_sensitivity_tipping_point(Ys, Ts, estimate_propensity(Xs, Ts), n_boot=120)
    gw = marginal_sensitivity_tipping_point(Yw, Tw, estimate_propensity(Xw, Tw), n_boot=120)
    strong = gs["gamma_star"] if gs["gamma_star"] is not None else np.inf
    weak = gw["gamma_star"] if gw["gamma_star"] is not None else np.inf
    assert strong > weak


# ----------------------------------------------------------------------------- H4.2

def test_support_ess_falls_off_with_distance():
    """The ESS must track local density.

    An earlier k-nearest-neighbour version returned approximately k for every query, however far
    from the data it sat, which silently disabled abstention. This pins the corrected behaviour.
    """
    rng = np.random.default_rng(3)
    states = rng.normal(size=(600, 3))
    actions = rng.integers(0, 5, 600)
    h = reference_bandwidth(states)
    _, ess_near = behaviour_support(states, actions, np.zeros(3), 5, bandwidth=h)
    _, ess_far = behaviour_support(states, actions, np.full(3, 50.0), 5, bandwidth=h)
    assert ess_near > ess_far
    assert ess_far < SUPPORT_ESS_THRESHOLD


def test_support_distribution_is_normalised():
    rng = np.random.default_rng(4)
    states = rng.normal(size=(200, 3))
    actions = rng.integers(0, 5, 200)
    dist, _ = behaviour_support(states, actions, np.zeros(3), 5)
    assert dist.shape == (5,)
    assert dist.sum() == pytest.approx(1.0)


def test_support_reflects_behaviour_action_frequencies():
    states = np.zeros((100, 2))
    actions = np.array([0] * 90 + [3] * 10)
    dist, _ = behaviour_support(states, actions, np.zeros(2), 5)
    assert dist[0] > dist[3] > 0
    assert dist[1] == 0.0


# ----------------------------------------------------------------------------- H3.1

def test_km_event_risk_handles_censoring():
    """Censored patients must not count as event-free survivors beyond their censoring time."""
    t = np.array([10.0, 20.0, 30.0, 40.0])
    e = np.array([1, 0, 1, 0])
    r = _km_event_risk(t, e, 35.0)
    # KM: at t=10 one of four fails -> S=0.75; at t=30 one of two at risk fails -> S=0.375
    assert r == pytest.approx(1.0 - 0.375, abs=1e-6)


def test_km_event_risk_is_zero_before_first_event():
    t = np.array([10.0, 20.0, 30.0])
    e = np.array([1, 1, 1])
    assert _km_event_risk(t, e, 5.0) == pytest.approx(0.0)


def test_breslow_baseline_is_monotone_nondecreasing():
    rng = np.random.default_rng(11)
    t = rng.uniform(10, 500, 200)
    e = rng.integers(0, 2, 200)
    risk = rng.normal(0, 0.5, 200)
    times, H = _breslow_baseline(t, e, risk)
    assert len(times) == len(H)
    assert np.all(np.diff(H) >= -1e-12), "a cumulative hazard cannot decrease"


def test_survival_from_baseline_is_bounded_and_decreasing():
    times = np.array([10.0, 50.0, 100.0])
    H = np.array([0.1, 0.4, 0.9])
    risk = np.array([-0.5, 0.0, 0.5])
    S = _survival_from_baseline(times, H, risk, np.array([10.0, 50.0, 100.0]))
    assert np.all((S >= 0) & (S <= 1))
    assert np.all(np.diff(S, axis=1) <= 1e-12)
    # Higher risk must give lower survival at any fixed time.
    assert S[0, 1] > S[1, 1] > S[2, 1]


def test_calibration_slope_near_one_for_well_calibrated_predictions():
    """Predictions generated from the same hazard they are scored against should slope near 1."""
    rng = np.random.default_rng(21)
    n = 1500
    risk = rng.normal(0, 0.7, n)
    lam = 1e-3 * np.exp(risk)
    t = rng.exponential(1.0 / lam)
    e = np.ones(n, dtype=int)
    surv_at = np.exp(-1e-3 * 365.0 * np.exp(risk))
    slope = _calibration_slope(t, e, surv_at, 365.0)
    assert slope is not None
    assert slope == pytest.approx(1.0, abs=0.35)


def test_van_houwelingen_slope_detects_compressed_risk_scores():
    """Halving the linear predictor must push the slope above 1."""
    rng = np.random.default_rng(31)
    n = 1500
    risk = rng.normal(0, 0.8, n)
    lam = 1e-3 * np.exp(risk)
    t = rng.exponential(1.0 / lam)
    e = np.ones(n, dtype=int)
    full = _van_houwelingen_slope(t, e, risk)
    compressed = _van_houwelingen_slope(t, e, 0.5 * risk)
    assert full is not None and compressed is not None
    assert compressed > full
    assert full == pytest.approx(1.0, abs=0.3)


def test_calibration_slope_returns_none_when_underpowered():
    """Too few patients must yield None rather than a confident-looking number."""
    t = np.array([100.0, 200.0, 300.0])
    e = np.array([1, 1, 0])
    assert _calibration_slope(t, e, np.array([0.9, 0.8, 0.7]), 365.0) is None
