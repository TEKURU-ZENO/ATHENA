"""Phase 2 Scientific Tests: CoxRidge, Identifiability, ODE Limiting Cases, CQR, and Simulator RL."""

from __future__ import annotations

import numpy as np
from athena_contracts import BiophysicalParameters
from athena_core import (
    CoxRidge,
    WeightedSplitConformal,
    concordance_index,
    integrated_brier_score,
    paired_bootstrap_difference,
    paired_bootstrap_ibs_difference,
    proportional_hazards_diagnostic,
    survival_calibration_at_landmarks,
    time_dependent_auc_with_ci,
    uno_c_index,
)
from athena_rl import CQLAgent, build_simulator_dataset, fitted_q_evaluation
from athena_simulation import (
    hill_kill_rate,
    local_identifiability,
    policy_observation,
    sample_prior_params,
    simulate,
)
from athena_vision import evaluate_instance_segmentation, segment_nuclei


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
    from athena_rl import N_CYCLES, discounted, rollout, sample_prior_params

    ds = build_simulator_dataset(n_patients=30, variant="oracle", seed=0)
    assert ds["origin"] == "SIMULATED_MECHANISTIC"
    assert ds["s"].shape[1] == 6  # includes time_remaining + resistant_fraction
    # Every episode endpoint must be terminal (at least 90 terminal transitions across 30*3 episodes)
    assert int((ds["d"] == 1.0).sum()) == 90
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

    # Verify finite-horizon terminal consistency: non-progressed episode reaching N_CYCLES MUST have done[-1] == 1.0
    p_low = BiophysicalParameters(r_S=0.035, r_R=0.020, alpha=0.6, beta=2.2, K=90.0, R0_fraction=0.01, E_max=0.14)
    ep_horizon = rollout(40.0, p_low, ag.chooser(), "oracle")
    assert ep_horizon.dones[-1] == 1.0
    assert np.isclose(ep_horizon.states[0][4], 1.0)  # time_remaining starts at 1.0
    if len(ep_horizon.actions) == N_CYCLES and not ep_horizon.progressed:
        assert np.isclose(ep_horizon.states[-1][4], 0.0)  # time_remaining reaches 0.0 at horizon end

    # Verify target-policy action evaluation V^pi(s0) = Q^pi_FQE(s0, pi(s0)) against held-out MC returns
    rng = np.random.default_rng(99)
    fqe_v0, mc_ret = [], []
    for _ in range(15):
        p_test = sample_prior_params(rng, 40.0)
        ep = rollout(40.0, p_test, ag.chooser(), "oracle")
        assert ep.dones[-1] == 1.0
        a0 = ag.act(ep.states[0])
        with torch.no_grad():
            fqe_v0.append(float(fqe_q(torch.tensor(ep.states[0])[None])[0, a0].item()))
        mc_ret.append(discounted(ep.rewards, ag.gamma))
    mae = float(np.mean(np.abs(np.array(fqe_v0) - np.array(mc_ret))))
    assert np.isfinite(mae) and mae < 15.0


def test_uno_c_ibs_paired_bootstrap_and_ph_diagnostic() -> None:
    rng = np.random.default_rng(123)
    n = 220
    X = rng.normal(size=(n, 3))
    true_b = np.array([1.5, -1.1, 0.0])
    t = np.exp(-0.8 * (X @ true_b)) * rng.exponential(scale=120.0, size=n)
    c_time = rng.exponential(scale=260.0, size=n)
    e = (t <= c_time).astype(int)
    t_obs = np.minimum(t, c_time)

    tr, te = np.arange(120), np.arange(120, n)
    mdl = CoxRidge(penalty=0.5).fit(X[tr], t_obs[tr], e[tr])
    r_te = mdl.predict_risk(X[te])

    uno_c = uno_c_index(t_obs[te], r_te, e[te])
    assert np.isfinite(uno_c) and uno_c > 0.70

    eval_t = np.percentile(t_obs[te][e[te] == 1], [20, 40, 60, 80])
    surv_te = mdl.predict_survival(X[te], eval_t)
    ibs = integrated_brier_score(t_obs[te], e[te], surv_te, eval_t)
    assert ibs["integrated_brier_score"] < ibs["integrated_brier_km_null"]

    # Paired IBS comparison against uniform baseline survival must favor true Cox model
    null_surv = np.full_like(surv_te, 0.5)
    ibs_diff = paired_bootstrap_ibs_difference(t_obs[te], e[te], surv_te, null_surv, eval_t, n_boot=200, seed=0)
    assert ibs_diff["observed_difference"] < 0.0

    # Landmark calibration check
    lm = np.percentile(t_obs[te][e[te] == 1], [30, 60])
    cal = survival_calibration_at_landmarks(t_obs[te], e[te], mdl.predict_survival(X[te], lm), lm, n_bins=3)
    first_key = list(cal.keys())[0]
    assert cal[first_key]["available"] is True and cal[first_key]["calibration_slope"] > 0.2

    td = time_dependent_auc_with_ci(t_obs[te], r_te, e[te], eval_times=eval_t[:2], n_boot=100, seed=0)
    assert td["iauc"] is not None and td["iauc"] > 0.70 and td["iauc_ci95"] is not None

    # Paired comparison: true model vs noise model must be positive & significant
    noise_risk = np.random.default_rng(999).normal(size=len(te))
    diff = paired_bootstrap_difference(
        lambda idx: concordance_index(t_obs[te][idx], r_te[idx], e[te][idx]),
        lambda idx: concordance_index(t_obs[te][idx], noise_risk[idx], e[te][idx]),
        len(te),
        n_boot=500,
        seed=0,
    )
    assert diff["observed_difference"] > 0.15
    assert diff["significant_at_005"] is True

    ph = proportional_hazards_diagnostic(X[tr], t_obs[tr], e[tr], mdl, ["f0", "f1", "f2"])
    assert ph["diagnostic_type"] == "exploratory_unadjusted_schoenfeld_rank_correlation"
    assert ph["n_covariates_active"] == 3
    assert ph["any_unadjusted_correlation_detected"] is False
    assert "limitation_note" in ph


def test_instance_segmentation_metrics_and_prior_ranges() -> None:
    import json
    from PIL import Image
    from athena_data import MANIFEST_DIR, ROOT

    gt = np.zeros((40, 40), dtype=np.int32)
    gt[4:14, 4:14] = 1
    gt[22:32, 22:32] = 2

    perfect = evaluate_instance_segmentation(gt, gt)
    assert perfect["f1"] == 1.0 and perfect["pq"] == 1.0 and perfect["aji"] == 1.0

    # Miss instance 2 completely -> TP=1, FN=1 -> recall=0.5, AJI=100/200=0.5
    half = gt.copy()
    half[half == 2] = 0
    res_half = evaluate_instance_segmentation(gt, half)
    assert res_half["tp"] == 1 and res_half["fn"] == 1
    assert np.isclose(res_half["recall"], 0.5)
    assert np.isclose(res_half["aji"], 0.5)

    # Verify warning-free segment_nuclei on one real TCGA-LUAD tile
    recs = [r for r in json.loads((MANIFEST_DIR / "wsi_fullres_tiles_manifest.json").read_text(encoding="utf-8")) if "error" not in r]
    rgb = np.asarray(Image.open(ROOT / recs[0]["tile_path"]).convert("RGB"))
    lbl, _, tf = segment_nuclei(rgb)
    assert int(lbl.max()) > 20 and tf > 0.5

    # Prior range overrides respected
    p_hi = sample_prior_params(np.random.default_rng(1), 40.0, ranges={"R0_fraction": (0.30, 0.35)})
    assert 0.30 <= p_hi.R0_fraction <= 0.35


def test_fqe_exact_analytical_finite_horizon_mdp() -> None:
    import torch
    from athena_rl import _fit_q

    # Deterministic 2-step finite-horizon MDP under action 0:
    # s0 -> (a=0, r=1.0, done=0) -> s1 -> (a=0, r=2.0, done=1) -> s2
    # Exact V^pi(s0) = 1.0 + 0.97 * 2.0 = 2.94; V^pi(s1) = 2.00
    s0 = np.array([1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    s1 = np.array([0.5, -0.5, 0.0, 0.0, 0.5], dtype=np.float32)
    s2 = np.array([0.2, -0.3, 0.0, 0.0, 0.0], dtype=np.float32)
    ds = {
        "s": np.tile(np.stack([s0, s1]), (64, 1)),
        "a": np.zeros(128, dtype=np.int64),
        "r": np.tile(np.array([1.0, 2.0], dtype=np.float32), 64),
        "s2": np.tile(np.stack([s1, s2]), (64, 1)),
        "d": np.tile(np.array([0.0, 1.0], dtype=np.float32), 64),
        "variant": "observable",
    }

    class FixedPi0(CQLAgent):
        def __init__(self) -> None:
            super().__init__("observable", alpha_cql=0.0, gamma=0.97)
            class _Q0(torch.nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = torch.zeros((x.shape[0], 5), dtype=torch.float32)
                    out[:, 0] = 10.0
                    return out
            self.q = _Q0()

    fqe_q = _fit_q(ds, FixedPi0(), alpha_cql=0.0, gamma=0.97, steps=800, seed=0, batch=64)
    with torch.no_grad():
        v0 = float(fqe_q(torch.tensor(s0)[None])[0, 0].item())
        v1 = float(fqe_q(torch.tensor(s1)[None])[0, 0].item())
    assert abs(v0 - 2.94) < 0.05
    assert abs(v1 - 2.00) < 0.05
