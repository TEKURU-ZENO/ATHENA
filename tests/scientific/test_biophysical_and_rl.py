"""Phase 2 Scientific Tests: CoxRidge, Identifiability, ODE Limiting Cases, CQR, and Simulator RL."""

from __future__ import annotations

import numpy as np
from athena_contracts import BiophysicalParameters
from athena_core import CoxRidge, WeightedSplitConformal, concordance_index
from athena_rl import CQLAgent, build_simulator_dataset, fitted_q_evaluation
from athena_simulation import (
    hill_kill_rate,
    local_identifiability,
    policy_observation,
    simulate,
)


def test_cox_ridge_and_concordance_index() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 4))
    true_b = np.array([1.2, -0.8, 0.5, 0.0])
    lin = X @ true_b
    t = np.exp(-0.5 * lin) * rng.exponential(scale=100.0, size=120)
    e = (rng.random(120) < 0.75).astype(int)
    mdl = CoxRidge(penalty=0.5).fit(X, t, e)
    c = concordance_index(t, mdl.predict_risk(X), e)
    assert c > 0.72


def test_lotka_volterra_pkpd_limiting_cases_and_identifiability() -> None:
    p = BiophysicalParameters(r_S=0.045, r_R=0.030, alpha=0.6, beta=2.0, K=80.0, R0_fraction=0.10, E_max=0.12)
    sim_nodrug = simulate(30.0, p, policy_observation, horizon_days=90, cycle_days=14)
    for _t, y, _u in sim_nodrug["trajectory"]:
        assert np.all(y >= 0.0)
        assert y[2] == 0.0 and y[3] == 0.0
    assert sim_nodrug["final_burden_ratio"] > 1.0
    assert hill_kill_rate(0.0, p) == 0.0
    assert np.isclose(hill_kill_rate(p.EC_50, p), 0.5 * p.E_max, atol=1e-9)

    ident = local_identifiability(40.0, p)
    assert ident["condition_number"] > 10.0  # confirms equifinality / poor identifiability from total burden alone


def test_weighted_split_conformal_exchangeable_vs_drift() -> None:
    rng = np.random.default_rng(42)
    y_cal = rng.normal(0.0, 1.0, size=300)
    cqr = WeightedSplitConformal(alpha=0.10, lambda_temp=0.0).fit(y_cal, np.full(300, -1.0), np.full(300, 1.0))
    cov_exch, _ = cqr.coverage(rng.normal(0.0, 1.0, size=300), np.full(300, -1.0), np.full(300, 1.0))
    cov_shift, _ = cqr.coverage(rng.normal(1.2, 1.3, size=300), np.full(300, -1.0), np.full(300, 1.0))
    assert cov_exch >= 0.85
    assert cov_shift < cov_exch


def test_simulator_cql_and_fqe_separation() -> None:
    import torch
    from athena_rl import discounted, rollout, sample_prior_params

    ds = build_simulator_dataset(n_patients=30, variant="oracle", seed=0)
    assert ds["origin"] == "SIMULATED_MECHANISTIC"
    ag = CQLAgent("oracle", alpha_cql=1.0).fit(ds, steps=600, seed=0)
    assert ag.origin == "SIMULATOR_TRAINED"
    fqe_q = fitted_q_evaluation(ds, ag, steps=600, seed=1)

    s_batch = torch.tensor(ds["s"][:10])
    with torch.no_grad():
        q_out = fqe_q(s_batch)
    assert q_out.shape == (10, 5)
    assert torch.isfinite(q_out).all()

    s0 = ds["s"][0]
    exp = ag.explain(s0)
    assert exp["origin"] == "SIMULATOR_TRAINED"
    assert len(exp["q_values"]) == 5

    # Verify target-policy action evaluation V^pi(s0) = Q^pi_FQE(s0, pi(s0)) against held-out MC returns
    rng = np.random.default_rng(99)
    fqe_v0, mc_ret = [], []
    for _ in range(15):
        p_test = sample_prior_params(rng, 40.0)
        ep = rollout(40.0, p_test, ag.chooser(), "oracle")
        a0 = ag.act(ep.states[0])
        with torch.no_grad():
            fqe_v0.append(float(fqe_q(torch.tensor(ep.states[0])[None])[0, a0].item()))
        mc_ret.append(discounted(ep.rewards, ag.gamma))
    mae = float(np.mean(np.abs(np.array(fqe_v0) - np.array(mc_ret))))
    assert np.isfinite(mae) and mae < 15.0
