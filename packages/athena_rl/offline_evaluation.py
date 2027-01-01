"""ATHENA Phase 6.4 (P6-401, P6-405..P6-409): Support-Logged Offline Dataset & IS / WIS / DR-OPE / FQE."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from athena_rl import ACTIONS, CYCLE_DAYS, N_CYCLES, Episode, QNet, _fit_q, rollout, state_vector
from athena_simulation import TOX_THRESHOLD, advance, observation, sample_prior_params


def build_support_logged_episodes(
    n_patients: int = 50,
    *,
    variant: str = "observable",
    seed: int = 6401,
    v0: float = 40.0,
) -> dict[str, Any]:
    """Generate offline trajectories under a stochastic behaviour policy with logged pi_b(a|s) across all 5 doses (P6-401)."""
    rng = np.random.default_rng(seed)
    episodes: list[dict[str, Any]] = []
    S, A, Rw, S2, D = [], [], [], [], []
    params_list = []

    def _beh_probs(obs: dict[str, float]) -> np.ndarray:
        # Smooth, clinically plausible stochastic exploration covering all 5 doses with positive support everywhere
        br = obs["burden_ratio"]
        tox = obs["toxicity"]
        if tox > 0.70:
            p = np.array([0.35, 0.35, 0.15, 0.10, 0.05], dtype=float)
        elif br < 0.85:
            p = np.array([0.30, 0.35, 0.18, 0.10, 0.07], dtype=float)
        else:
            p = np.array([0.10, 0.25, 0.25, 0.20, 0.20], dtype=float)
        return p / p.sum()

    for _ in range(n_patients):
        p = sample_prior_params(rng, v0)
        params_list.append(p)
        for _rep in range(2):
            y = np.array([v0 * (1.0 - p.R0_fraction), v0 * p.R0_fraction, 0.0, 0.0, 0.0], dtype=float)
            nadir, prev_r, last = v0, 1.0, 0.0
            ep_s, ep_a, ep_r, ep_d, ep_pb = [], [], [], [], []
            ret = 0.0
            ttp = float(N_CYCLES * CYCLE_DAYS)
            prog = False
            for k in range(N_CYCLES):
                obs = observation(y, v0, last, day=float(k * CYCLE_DAYS))
                time_rem = float(N_CYCLES - k) / float(N_CYCLES)
                sv = state_vector(obs, prev_r, variant, time_remaining=time_rem)
                pb = _beh_probs(obs)
                a_idx = int(rng.choice(len(ACTIONS), p=pb))
                prev_r = obs["burden_ratio"]
                y = advance(y, ACTIONS[a_idx], p, CYCLE_DAYS)
                last = ACTIONS[a_idx]
                tot = float(y[0] + y[1])
                nadir = min(nadir, tot)
                progressed = tot >= 1.2 * nadir and tot > nadir
                rew = (0.0 if progressed else 1.0) - 0.5 * max(0.0, float(y[4]) - TOX_THRESHOLD)
                done = progressed or (k == N_CYCLES - 1)
                ep_s.append(sv)
                ep_a.append(a_idx)
                ep_r.append(rew)
                ep_d.append(1.0 if done else 0.0)
                ep_pb.append(pb)
                ret += rew
                if progressed:
                    ttp, prog = float((k + 1) * CYCLE_DAYS), True
                    break
            rem_end = max(0.0, float(N_CYCLES - len(ep_a)) / float(N_CYCLES))
            ep_s.append(state_vector(observation(y, v0, last, day=float(len(ep_a) * CYCLE_DAYS)), prev_r, variant, time_remaining=rem_end))
            for t in range(len(ep_a)):
                S.append(ep_s[t])
                A.append(ep_a[t])
                Rw.append(ep_r[t])
                S2.append(ep_s[t + 1])
                D.append(ep_d[t])
            episodes.append(
                {
                    "states": ep_s,
                    "actions": ep_a,
                    "rewards": ep_r,
                    "dones": ep_d,
                    "beh_probs": ep_pb,
                    "ret": ret,
                    "ttp_days": ttp,
                    "progressed": prog,
                }
            )

    return {
        "s": np.asarray(S, dtype=np.float32),
        "a": np.asarray(A, dtype=np.int64),
        "r": np.asarray(Rw, dtype=np.float32),
        "s2": np.asarray(S2, dtype=np.float32),
        "d": np.asarray(D, dtype=np.float32),
        "episodes": episodes,
        "params": params_list,
        "variant": variant,
        "origin": "SIMULATED_MECHANISTIC",
    }


def _trajectory_importance_weights(
    episodes: list[dict[str, Any]],
    target_prob_fn: Callable[[np.ndarray], np.ndarray],
    *,
    max_step_ratio: float = 5.0,
    max_traj_weight: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clipped trajectory importance ratios rho_i and undiscounted returns G_i."""
    rhos = np.zeros(len(episodes), dtype=float)
    rets = np.zeros(len(episodes), dtype=float)
    for i, ep in enumerate(episodes):
        rho = 1.0
        for s_t, a_t, pb_t in zip(ep["states"][:-1], ep["actions"], ep["beh_probs"]):
            pi_e = target_prob_fn(s_t)
            ratio = float(pi_e[a_t]) / max(float(pb_t[a_t]), 1e-3)
            rho *= min(ratio, max_step_ratio)
            if rho > max_traj_weight:
                rho = max_traj_weight
                break
        rhos[i] = rho
        rets[i] = float(ep["ret"])
    return rhos, rets


def evaluate_importance_sampling(
    episodes: list[dict[str, Any]],
    target_prob_fn: Callable[[np.ndarray], np.ndarray],
) -> dict[str, float]:
    """Ordinary Importance Sampling (IS), Weighted IS (WIS), and trajectory Kish ESS (P6-405..P6-407)."""
    rhos, rets = _trajectory_importance_weights(episodes, target_prob_fn)
    is_est = float(np.mean(rhos * rets))
    sum_w = float(np.sum(rhos))
    wis_est = float(np.sum(rhos * rets) / sum_w) if sum_w > 1e-12 else float("nan")
    ess = float((sum_w ** 2) / max(float(np.sum(rhos ** 2)), 1e-12)) if sum_w > 1e-12 else 0.0
    return {
        "is_estimate": round(is_est, 4),
        "wis_estimate": round(wis_est, 4) if np.isfinite(wis_est) else None,
        "effective_sample_size": round(ess, 2),
        "max_trajectory_weight": round(float(np.max(rhos)), 4) if len(rhos) else 0.0,
    }


def evaluate_fqe_and_doubly_robust_ope(
    ds: dict[str, Any],
    target_agent: Any,
    target_prob_fn: Callable[[np.ndarray], np.ndarray],
    *,
    gamma: float = 0.99,
    fqe_steps: int = 800,
    seed: int = 6409,
) -> dict[str, float]:
    """Consistent finite-horizon FQE (P6-409) + step-wise Doubly Robust OPE (Jiang & Li 2016, P6-408)."""
    fqe_q: QNet = _fit_q(ds, target_policy=target_agent, alpha_cql=0.0, gamma=gamma, steps=fqe_steps, seed=seed)
    episodes = ds["episodes"]

    fqe_vals: list[float] = []
    dr_vals: list[float] = []

    with torch.no_grad():
        for ep in episodes:
            s0 = torch.tensor(np.asarray(ep["states"][0:1], dtype=np.float32), dtype=torch.float32)
            q0 = fqe_q(s0)[0].numpy()
            pi0 = target_prob_fn(ep["states"][0])
            v0 = float(np.dot(pi0, q0))
            fqe_vals.append(v0)

            # Step-wise Doubly Robust estimator: V_DR = V(s_0) + sum_t gamma^t rho_{0:t} (r_t + gamma V(s_{t+1}) - Q(s_t, a_t))
            v_dr = v0
            rho = 1.0
            disc = 1.0
            T = len(ep["actions"])
            for t in range(T):
                st = ep["states"][t]
                at = ep["actions"][t]
                rt = float(ep["rewards"][t])
                done_t = float(ep["dones"][t])
                pb_t = ep["beh_probs"][t]
                pi_t = target_prob_fn(st)
                rho = min(50.0, rho * min(5.0, float(pi_t[at]) / max(float(pb_t[at]), 1e-3)))

                q_st = float(fqe_q(torch.tensor(st[None, :], dtype=torch.float32))[0, at].item())
                if done_t >= 0.5:
                    v_next = 0.0
                else:
                    s_next = ep["states"][t + 1]
                    q_sn = fqe_q(torch.tensor(s_next[None, :], dtype=torch.float32))[0].numpy()
                    v_next = float(np.dot(target_prob_fn(s_next), q_sn))

                v_dr += disc * rho * (rt + gamma * v_next - q_st)
                disc *= gamma
            dr_vals.append(v_dr)

    return {
        "fqe_estimate": round(float(np.mean(fqe_vals)), 4),
        "dr_ope_estimate": round(float(np.mean(dr_vals)), 4),
    }


def evaluate_subgroup_ess(
    episodes: list[dict[str, Any]],
    target_prob_fn: Callable[[np.ndarray], np.ndarray],
) -> dict[str, dict[str, float | None]]:
    """Compute trajectory effective sample size & WIS stratified by clinical risk subgroups (P6-405)."""
    high_tox = [ep for ep in episodes if any(float(s[2]) >= 0.60 for s in ep["states"])]
    low_tox = [ep for ep in episodes if all(float(s[2]) < 0.60 for s in ep["states"])]
    prog_eps = [ep for ep in episodes if ep.get("progressed")]
    pf_eps = [ep for ep in episodes if not ep.get("progressed")]

    out: dict[str, dict[str, float | None]] = {}
    for name, subset in (
        ("high_toxicity_trajectories", high_tox),
        ("low_toxicity_trajectories", low_tox),
        ("progressed_trajectories", prog_eps),
        ("progression_free_trajectories", pf_eps),
    ):
        if len(subset) < 3:
            out[name] = {"n_trajectories": float(len(subset)), "effective_sample_size": 0.0, "wis_estimate": None}
        else:
            res = evaluate_importance_sampling(subset, target_prob_fn)
            out[name] = {
                "n_trajectories": float(len(subset)),
                "effective_sample_size": res["effective_sample_size"],
                "wis_estimate": res["wis_estimate"],
            }
    return out
