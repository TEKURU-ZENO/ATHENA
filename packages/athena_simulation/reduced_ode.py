"""ATHENA Phase 4.2E (P4-204 / P4-H2.2): Reduced-Parameter Mechanistic ODE Family & Identifiability.

Phase 3's H2.2 established that the 7-parameter Lotka-Volterra + PK/PD model has Jacobian rank 2
and FIM condition number ~8.22e24 under annual GDC follow-up spacing (0/7 parameters identifiable).

This module implements a parsimonious reduced ODE hierarchy:
- Tier-1A (2 parameters): aggregate net growth rate `g` and treatment suppression `kappa`:
      dB/dt = (g - kappa * u(t)) * B,   B(0) = B0 known
- Tier-1B (3 parameters): logistic carrying-capacity extension (`g`, `kappa`, `K`):
      dB/dt = g * B * (1 - B / K) - kappa * u(t) * B,   B(0) = B0 known

and runs exact three-tier IdentifiabilityReport evaluation (structural SVD rank, practical FIM
condition number + two-sided 95% profile-likelihood bounds, posterior variance shrinkage) across
realistic clinical surveillance cadences (annual GDC, quarterly RECIST, bi-monthly trial RECIST).
All simulated observations are strictly tagged SIMULATED_MECHANISTIC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from athena_contracts import (
    IdentifiabilityReport,
    PosteriorUncertainty,
    PracticalIdentifiability,
    ProvenanceOrigin,
    StructuralIdentifiability,
)

# Piecewise-constant intermittent treatment schedule u(t) in [0, 1] so growth `g` and kill `kappa`
# are excited separately (on-therapy cycles vs treatment holiday).
def default_intermittent_dose(t_day: float) -> float:
    cycle = int(t_day // 28.0)
    return 1.0 if (cycle % 3 != 2) else 0.0


def simulate_reduced_ode(
    times: np.ndarray,
    params: dict[str, float],
    *,
    b0: float = 40.0,
    model_tier: str = "tier1a_2param",
    dt: float = 0.5,
) -> np.ndarray:
    """Integrate Tier-1A (2-param) or Tier-1B (3-param) aggregate tumour-burden ODE with RK4."""
    g = float(params["g"])
    kappa = float(params["kappa"])
    K = float(params.get("K", 1e6))
    t_sorted = np.asarray(times, dtype=float)
    t_max = float(np.max(t_sorted))
    n_steps = max(1, int(np.ceil(t_max / dt)))
    grid_t = np.linspace(0.0, n_steps * dt, n_steps + 1)
    B = np.empty(n_steps + 1, dtype=float)
    B[0] = b0

    def rhs(b: float, t_val: float) -> float:
        u = default_intermittent_dose(t_val)
        if model_tier == "tier1a_2param":
            return (g - kappa * u) * b
        return g * b * (1.0 - b / max(K, 1e-3)) - kappa * u * b

    for k in range(n_steps):
        tk = grid_t[k]
        bk = max(B[k], 1e-6)
        k1 = rhs(bk, tk)
        k2 = rhs(max(bk + 0.5 * dt * k1, 1e-6), tk + 0.5 * dt)
        k3 = rhs(max(bk + 0.5 * dt * k2, 1e-6), tk + 0.5 * dt)
        k4 = rhs(max(bk + dt * k3, 1e-6), tk + dt)
        B[k + 1] = float(np.clip(bk + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 1e-6, 1e5))

    return np.interp(t_sorted, grid_t, B)


def _log_sensitivity_jacobian(
    times: np.ndarray,
    true_params: dict[str, float],
    param_names: list[str],
    *,
    b0: float,
    model_tier: str,
    rel_eps: float = 1e-3,
) -> np.ndarray:
    """Jacobian d log(B(t)) / d log(theta) of shape (len(times), len(param_names))."""
    J = np.zeros((len(times), len(param_names)), dtype=float)
    for idx, name in enumerate(param_names):
        val = true_params[name]
        p_hi = dict(true_params); p_hi[name] = val * np.exp(rel_eps)
        p_lo = dict(true_params); p_lo[name] = val * np.exp(-rel_eps)
        y_hi = np.log(simulate_reduced_ode(times, p_hi, b0=b0, model_tier=model_tier))
        y_lo = np.log(simulate_reduced_ode(times, p_lo, b0=b0, model_tier=model_tier))
        J[:, idx] = (y_hi - y_lo) / (2.0 * rel_eps)
    return J


def evaluate_reduced_ode_identifiability(
    times: list[float],
    *,
    model_tier: str = "tier1a_2param",
    noise_sd: float = 0.15,
    b0: float = 40.0,
    seed: int = 4220,
) -> dict[str, Any]:
    """Run 3-tier identifiability (structural, practical profile likelihood, posterior) on one cadence."""
    t_arr = np.asarray(times, dtype=float)
    if model_tier == "tier1a_2param":
        param_names = ["g", "kappa"]
        true_params = {"g": 0.015, "kappa": 0.028}
        bounds_log = [(-7.0, -1.5), (-7.0, -1.0)]
    else:
        param_names = ["g", "kappa", "K"]
        true_params = {"g": 0.018, "kappa": 0.026, "K": 180.0}
        bounds_log = [(-7.0, -1.5), (-7.0, -1.0), (np.log(50.0), np.log(2000.0))]

    n_p = len(param_names)
    rng = np.random.default_rng(seed)
    y_true = np.log(simulate_reduced_ode(t_arr, true_params, b0=b0, model_tier=model_tier))
    # Zero-mean fixed-seed simulated observations for reproducible schedule probing
    y_obs = y_true + rng.normal(0.0, noise_sd, size=len(t_arr))

    # 1. Structural identifiability via SVD of log-parameter Jacobian
    J = _log_sensitivity_jacobian(t_arr, true_params, param_names, b0=b0, model_tier=model_tier)
    _, svals, vt = np.linalg.svd(J, full_matrices=False)
    rank_tol = max(1e-3 * float(svals[0]), 1e-6) if len(svals) else 1e-6
    rank = int(np.sum(svals > rank_tol))
    null_dirs = vt[svals <= rank_tol]
    participation = {
        name: float(np.sum(null_dirs[:, idx] ** 2)) if len(null_dirs) else 0.0
        for idx, name in enumerate(param_names)
    }
    struct_id = [name for name in param_names if participation[name] <= 0.5]
    struct_unid = [name for name in param_names if participation[name] > 0.5]

    # 2. Practical identifiability: FIM condition number + 95% profile likelihood bounds (Delta 2*NLL <= 3.841)
    fim = (J.T @ J) / (noise_sd ** 2)
    eigvals = np.linalg.eigvalsh(fim)
    cond = float(eigvals[-1] / max(eigvals[0], 1e-30)) if len(eigvals) else float("inf")

    def nll_vec(log_theta: np.ndarray) -> float:
        p = {name: float(np.exp(log_theta[i])) for i, name in enumerate(param_names)}
        pred = np.log(simulate_reduced_ode(t_arr, p, b0=b0, model_tier=model_tier))
        return 0.5 * float(np.sum(((y_obs - pred) / noise_sd) ** 2))

    x0 = np.array([np.log(true_params[name]) for name in param_names], dtype=float)
    opt = minimize(nll_vec, x0, method="L-BFGS-B", bounds=bounds_log)
    mle_log = opt.x
    min_nll = float(opt.fun)

    profile_bounds: dict[str, tuple[float | None, float | None]] = {}
    for idx, name in enumerate(param_names):
        lo_b, hi_b = bounds_log[idx]
        grid = np.linspace(lo_b, hi_b, 41)
        prof_vals: list[float] = []
        for g_val in grid:
            if n_p == 1:
                prof_vals.append(nll_vec(np.array([g_val])))
            else:
                other_idx = [k for k in range(n_p) if k != idx]
                other_bounds = [bounds_log[k] for k in other_idx]
                other_init = mle_log[other_idx]

                def sub_obj(sub_x: np.ndarray) -> float:
                    full = np.empty(n_p, dtype=float)
                    full[idx] = g_val
                    for pos, k in enumerate(other_idx):
                        full[k] = sub_x[pos]
                    return nll_vec(full)

                sub_res = minimize(sub_obj, other_init, method="L-BFGS-B", bounds=other_bounds, options={"maxiter": 60})
                prof_vals.append(float(sub_res.fun))
        delta_2nll = 2.0 * (np.asarray(prof_vals) - min_nll)
        inside = np.where(delta_2nll <= 3.841)[0]
        if len(inside) == 0:
            profile_bounds[name] = (None, None)
        else:
            left_bounded = int(inside[0]) > 0
            right_bounded = int(inside[-1]) < len(grid) - 1
            lo_val = float(np.exp(grid[inside[0]])) if left_bounded else None
            hi_val = float(np.exp(grid[inside[-1]])) if right_bounded else None
            profile_bounds[name] = (lo_val, hi_val)

    n_both_bounded = sum(1 for lo, hi in profile_bounds.values() if lo is not None and hi is not None)
    if n_both_bounded == n_p and cond < 1e4:
        prac_class = "IDENTIFIABLE"
    elif n_both_bounded > 0:
        prac_class = "PRACTICALLY_WEAK"
    else:
        prac_class = "NON_IDENTIFIABLE"

    # 3. Posterior uncertainty via importance sampling around wide log-normal prior (prior_sd = 1.0)
    prior_sd = 1.0
    prior_draws = rng.normal(loc=x0, scale=prior_sd, size=(1500, n_p))
    log_w = np.array([-nll_vec(draw) for draw in prior_draws], dtype=float)
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w /= float(np.sum(w))
    ess = float(1.0 / np.sum(w ** 2))

    param_intervals: dict[str, dict[str, float]] = {}
    shrinkage: dict[str, float] = {}
    point_allowed: dict[str, bool] = {}
    for idx, name in enumerate(param_names):
        samples_lin = np.exp(prior_draws[:, idx])
        order = np.argsort(samples_lin)
        cdf = np.cumsum(w[order])
        p05 = float(samples_lin[order[np.searchsorted(cdf, 0.05)]])
        med = float(samples_lin[order[np.searchsorted(cdf, 0.50)]])
        p95 = float(samples_lin[order[np.searchsorted(cdf, 0.95)]])
        param_intervals[name] = {"p05": p05, "median": med, "p95": p95}

        post_mean_log = float(np.sum(w * prior_draws[:, idx]))
        post_var_log = float(np.sum(w * (prior_draws[:, idx] - post_mean_log) ** 2))
        shrink = float(max(0.0, 1.0 - post_var_log / (prior_sd ** 2)))
        shrinkage[name] = shrink

        lo, hi = profile_bounds[name]
        point_allowed[name] = bool(
            (name in struct_id) and (lo is not None and hi is not None) and (shrink >= 0.25)
        )

    aic = float(2.0 * n_p + 2.0 * min_nll)
    report = IdentifiabilityReport(
        origin=ProvenanceOrigin.SIMULATED_MECHANISTIC,
        structural_identifiability=StructuralIdentifiability(
            method="SVD of log-parameter sensitivity Jacobian d log(B)/d log(theta)",
            jacobian_rank=rank,
            n_parameters=n_p,
            structurally_identifiable=(rank == n_p),
            structurally_identifiable_params=struct_id,
            structurally_unidentifiable_params=struct_unid,
            notes=f"Singular values: {[round(float(v), 5) for v in svals]}. Null participation: {participation}.",
        ),
        practical_identifiability=PracticalIdentifiability(
            fim_condition_number=cond,
            classification=prac_class,
            profile_bounds_95=profile_bounds,
            n_observations=len(t_arr),
            notes=f"{n_both_bounded}/{n_p} parameters bounded on both sides at 95% profile likelihood.",
        ),
        posterior_uncertainty=PosteriorUncertainty(
            parameter_intervals=param_intervals,
            prior_variance_shrinkage_ratio=shrinkage,
            point_estimate_allowed=point_allowed,
        ),
        warning="SIMULATED_MECHANISTIC schedule probe; does not represent empirical patient calibration.",
    )
    return {
        "model_tier": model_tier,
        "n_parameters": n_p,
        "observation_days": [float(v) for v in t_arr],
        "noise_sd": noise_sd,
        "aic": aic,
        "posterior_ess": ess,
        "n_both_sided_profile_bounded": n_both_bounded,
        "n_point_estimates_allowed": int(sum(point_allowed.values())),
        "all_params_identifiable": bool(rank == n_p and n_both_bounded == n_p and all(point_allowed.values())),
        "identifiability_report": report.model_dump(mode="json"),
    }


def run_p4_h2_2_reduced_ode_suite() -> dict[str, Any]:
    """Compare Tier-1A (2p) and Tier-1B (3p) ODEs across annual, quarterly, and bi-monthly cadences."""
    cadences = {
        "annual_gdc_4visits": [364.0, 728.0, 1092.0, 1456.0],
        "quarterly_recist_5visits": [84.0, 168.0, 252.0, 336.0, 420.0],
        "bimonthly_trial_6visits": [56.0, 112.0, 168.0, 224.0, 280.0, 336.0],
    }
    results: dict[str, Any] = {}
    for tier in ("tier1a_2param", "tier1b_3param"):
        results[tier] = {}
        for cname, times in cadences.items():
            results[tier][cname] = evaluate_reduced_ode_identifiability(times, model_tier=tier, noise_sd=0.15)

    tier1a_quarterly_ok = bool(results["tier1a_2param"]["quarterly_recist_5visits"]["all_params_identifiable"])
    tier1b_bimonthly_ok = bool(results["tier1b_3param"]["bimonthly_trial_6visits"]["all_params_identifiable"])
    return {
        "stage": "4.2E-P4-204",
        "hypothesis_id": "P4-H2.2",
        "origin": ProvenanceOrigin.SIMULATED_MECHANISTIC.value,
        "h2_2_phase3_7param_anchor": {
            "n_parameters": 7,
            "jacobian_rank": 2,
            "fim_condition_number": 8.215591352170292e24,
            "n_point_estimates_allowed": 0,
        },
        "cadence_sweep": results,
        "schedule_identifiability_summary": {
            "tier1a_2param_quarterly_identifiable": tier1a_quarterly_ok,
            "tier1b_3param_bimonthly_identifiable": tier1b_bimonthly_ok,
        },
        "warning": (
            "Schedule identifiability establishes which reduced model CAN be recovered once serial "
            "quantitative imaging/RECIST + dosing observations exist. It does NOT unlock "
            "MECHANISTIC_INFERENCE_VALIDATED without an admissible empirical cohort (P4.2D)."
        ),
    }
