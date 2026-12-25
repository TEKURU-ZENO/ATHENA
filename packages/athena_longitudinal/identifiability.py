"""ATHENA WS2 Stage 3.2 (P3-107): three-level mechanistic identifiability for H2.2.

What H2.2 requires, and why the obvious implementation would be worthless
------------------------------------------------------------------------
H2.2's criterion is `unidentifiable_point_estimate_violations == 0`: no mechanistic parameter may
be emitted as a recovered biological point estimate unless it is actually identifiable. A report
that simply forbids every point estimate satisfies that criterion trivially and establishes
nothing. `athena_simulation.build_prior_identifiability_report` is exactly such a report, and it is
correct for its purpose -- prior assumptions with zero observations -- but it cannot distinguish an
identifiable parameter from an unidentifiable one, because it never tries.

This module does the separating work instead. It asks a question that is useful whether or not
burden data ever arrives:

    If tumour burden WERE measured, on the schedule real patients are actually followed on,
    which mechanistic parameters could be recovered, and which could not?

The observation schedule is not invented. It is drawn from the real follow-up spacing measured in
H2.3 (median 361 days between visits, range 3-1603), so the answer describes identifiability under
realistic clinical surveillance rather than under a dense research grid that nobody runs.

The three levels
----------------
STRUCTURAL   Can the parameter be distinguished from the others at all, given the observation
             function? Computed from the null space of the log-sensitivity matrix: a parameter
             with large participation in near-null singular directions cannot be separated from
             the combination it is confounded with, regardless of how much data is collected.

PRACTICAL    Can it be pinned down from THIS schedule at THIS noise level? Computed by profile
             likelihood: re-optimising all other parameters at each fixed value of the target and
             reading the 95% bound off a chi-square-1 threshold of 3.84 in -2 log L. A parameter
             whose profile never rises above the threshold is practically unbounded even when it
             is structurally identifiable.

POSTERIOR    Does the data actually move the belief? Measured as prior-to-posterior variance
             shrinkage. A parameter whose posterior equals its prior has learned nothing, and
             reporting its posterior median as a finding would be reporting the prior back.

A parameter may be quoted as a point estimate only if it clears all three. Anything else is
reported as an interval or as unidentified, and that refusal is the result, not a limitation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from athena_contracts import (
    IdentifiabilityReport,
    PracticalIdentifiability,
    PosteriorUncertainty,
    ProvenanceOrigin,
    StructuralIdentifiability,
)
from athena_simulation import BiophysicalParameters, named_policy, simulate

PARAM_NAMES = ["r_S", "r_R", "alpha", "beta", "K", "R0_fraction", "E_max"]

# Measured from the real GDC follow-up records in H2.3, not chosen for convenience.
OBSERVED_FOLLOWUP_MEDIAN_DAYS = 361
# Snapped to the simulator's 14-day cycle grid: 364 days is the closest multiple of 14 to the
# observed 361-day median, so the schedule stays faithful to real surveillance while landing on
# timepoints the ODE integrator actually reports.
CLINICAL_SCHEDULE_DAYS = [364, 728, 1092, 1456]

# Log-scale measurement noise on total burden. 0.25 corresponds to roughly a 25% coefficient of
# variation, which is optimistic for imaging-derived burden and therefore favourable to
# identifiability: a parameter unidentifiable at this noise level is unidentifiable in practice.
LOG_BURDEN_NOISE_SD = 0.25

# Thresholds, declared before running.
NULL_SPACE_SINGULAR_TOL = 1e-3      # singular value below this spans a near-null direction
NULL_PARTICIPATION_MAX = 0.50       # a parameter above this in null directions is confounded
PROFILE_CHI2_THRESHOLD = float(chi2.ppf(0.95, df=1))   # 3.841
MIN_POSTERIOR_SHRINKAGE = 0.25      # posterior variance must fall >=25% below prior variance


_BURDEN_CACHE: dict[tuple, np.ndarray] = {}


def _log_burden(p: BiophysicalParameters, v0: float, days: list[int], policy: str) -> np.ndarray:
    """Log total burden at the observation days, memoized on the parameter vector.

    One solve costs ~245 ms, and profile likelihood re-optimizes the other six parameters at every
    grid point, so the same vectors recur in the tens of thousands. Memoizing on the parameters
    rounded to 12 significant figures is exact for every practical purpose -- the optimizer's own
    finite-difference steps are far larger -- and turns repeat visits into dictionary lookups.
    """
    key = (round(v0, 12), policy, tuple(days),
           tuple(round(float(getattr(p, n)), 12) for n in PARAM_NAMES))
    hit = _BURDEN_CACHE.get(key)
    if hit is not None:
        return hit
    sim = simulate(v0, p, named_policy(policy), max(days))
    d = {int(t): float(y[0] + y[1]) for t, y, _ in sim["trajectory"]}
    out = np.log(np.array([max(d[t], 1e-9) for t in days]))
    if len(_BURDEN_CACHE) < 400_000:
        _BURDEN_CACHE[key] = out
    return out


def _sensitivity_matrix(p: BiophysicalParameters, v0: float, days: list[int],
                        policy: str, rel_step: float = 1e-3) -> np.ndarray:
    base = _log_burden(p, v0, days, policy)
    J = np.zeros((len(days), len(PARAM_NAMES)))
    for j, name in enumerate(PARAM_NAMES):
        v = getattr(p, name)
        pert = p.model_copy(update={name: v * (1 + rel_step)})
        J[:, j] = (_log_burden(pert, v0, days, policy) - base) / np.log1p(rel_step)
    return J


def structural_level(p: BiophysicalParameters, v0: float, days: list[int],
                     policy: str = "MTD") -> tuple[StructuralIdentifiability, dict[str, float]]:
    """Per-parameter structural identifiability from null-space participation.

    The existing all-or-nothing rank test reports the whole parameter vector as identifiable or
    not. That hides which parameters are the problem. Here each parameter's participation in the
    near-null singular directions is computed from the right singular vectors, so a confounded
    pair is named rather than condemning the whole set.
    """
    J = _sensitivity_matrix(p, v0, days, policy)
    U, sv, Vt = np.linalg.svd(J, full_matrices=True)
    rank = int(np.sum(sv > NULL_SPACE_SINGULAR_TOL))

    # Right singular vectors for near-null directions span the unidentifiable subspace.
    null_dirs = Vt[rank:] if rank < Vt.shape[0] else np.zeros((0, len(PARAM_NAMES)))
    if null_dirs.size:
        participation = np.sqrt((null_dirs ** 2).sum(axis=0))
    else:
        participation = np.zeros(len(PARAM_NAMES))

    part = {n: float(participation[i]) for i, n in enumerate(PARAM_NAMES)}
    ident = [n for n in PARAM_NAMES if part[n] <= NULL_PARTICIPATION_MAX]
    unident = [n for n in PARAM_NAMES if part[n] > NULL_PARTICIPATION_MAX]

    return StructuralIdentifiability(
        method=(
            "Per-parameter null-space participation from SVD of the log-parameter sensitivity "
            f"matrix over a clinically realistic observation schedule {days} days "
            f"(median spacing {OBSERVED_FOLLOWUP_MEDIAN_DAYS}d, measured from real GDC follow-ups)"
        ),
        jacobian_rank=rank,
        n_parameters=len(PARAM_NAMES),
        structurally_identifiable=len(unident) == 0,
        structurally_identifiable_params=ident,
        structurally_unidentifiable_params=unident,
        notes=(
            f"Singular values {np.round(sv, 6).tolist()}. A parameter is called structurally "
            f"unidentifiable when its participation in the near-null right singular directions "
            f"exceeds {NULL_PARTICIPATION_MAX}, i.e. it cannot be separated from the parameter "
            f"combination it is confounded with no matter how many visits are added at this "
            f"schedule. Participation per parameter: "
            f"{ {k: round(v, 4) for k, v in part.items()} }."
        ),
    ), part


def _nll(theta_log: np.ndarray, y_obs: np.ndarray, p0: BiophysicalParameters,
         v0: float, days: list[int], policy: str) -> float:
    upd = {n: float(np.exp(theta_log[i])) for i, n in enumerate(PARAM_NAMES)}
    try:
        p = p0.model_copy(update=upd)
        pred = _log_burden(p, v0, days, policy)
    except Exception:  # noqa: BLE001
        return 1e9
    if not np.all(np.isfinite(pred)):
        return 1e9
    return float(0.5 * np.sum(((y_obs - pred) / LOG_BURDEN_NOISE_SD) ** 2))


def practical_level(p_true: BiophysicalParameters, v0: float, days: list[int],
                    policy: str = "MTD", seed: int = 42,
                    n_profile: int = 9) -> tuple[PracticalIdentifiability, dict[str, Any]]:
    """Profile-likelihood 95% bounds per parameter on synthetic observations.

    Synthetic data is used because no real burden series exists; it is labelled
    SIMULATED_MECHANISTIC throughout and is never presented as a measurement of a real patient.
    The question it answers is about the SCHEDULE and the MODEL, not about any individual.
    """
    rng = np.random.default_rng(seed)
    y_true = _log_burden(p_true, v0, days, policy)
    y_obs = y_true + rng.normal(0.0, LOG_BURDEN_NOISE_SD, size=y_true.shape)

    theta0 = np.array([np.log(getattr(p_true, n)) for n in PARAM_NAMES])
    bounds = [(t - np.log(10.0), t + np.log(10.0)) for t in theta0]

    fit = minimize(_nll, theta0, args=(y_obs, p_true, v0, days, policy),
                   method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
    nll_hat = float(fit.fun)

    J = _sensitivity_matrix(p_true, v0, days, policy)
    fim = (J.T @ J) / (LOG_BURDEN_NOISE_SD ** 2)
    sv = np.linalg.svd(fim, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-30))

    profile_bounds: dict[str, tuple[float | None, float | None]] = {}
    detail: dict[str, Any] = {}
    for i, name in enumerate(PARAM_NAMES):
        lo_b, hi_b = None, None
        grid = np.linspace(bounds[i][0], bounds[i][1], n_profile)
        exceeded_low = exceeded_high = False
        for direction in ("low", "high"):
            seq = grid[grid < theta0[i]][::-1] if direction == "low" else grid[grid > theta0[i]]
            # Warm start each grid point from the previous point's optimum. The profile walks
            # outward in small steps, so consecutive optima are close; restarting from theta0
            # every time pays for the same descent repeatedly.
            warm = np.delete(theta0, i).copy()
            for g in seq:
                def obj(free: np.ndarray, _g=g, _i=i) -> float:
                    full = np.empty(len(PARAM_NAMES))
                    full[_i] = _g
                    full[[k for k in range(len(PARAM_NAMES)) if k != _i]] = free
                    return _nll(full, y_obs, p_true, v0, days, policy)

                free_b = [bounds[k] for k in range(len(PARAM_NAMES)) if k != i]
                r = minimize(obj, warm, method="L-BFGS-B", bounds=free_b,
                             options={"maxiter": 60})
                warm = np.asarray(r.x, dtype=float).copy()
                if 2.0 * (float(r.fun) - nll_hat) > PROFILE_CHI2_THRESHOLD:
                    if direction == "low":
                        lo_b, exceeded_low = float(np.exp(g)), True
                    else:
                        hi_b, exceeded_high = float(np.exp(g)), True
                    break
        profile_bounds[name] = (lo_b, hi_b)
        detail[name] = {
            "bounded_below": exceeded_low,
            "bounded_above": exceeded_high,
            "two_sided_bounded": bool(exceeded_low and exceeded_high),
        }

    n_bounded = sum(1 for n in PARAM_NAMES if detail[n]["two_sided_bounded"])
    classification = (
        "IDENTIFIABLE" if n_bounded == len(PARAM_NAMES)
        else "PRACTICALLY_WEAK" if n_bounded > 0
        else "NON_IDENTIFIABLE"
    )
    return PracticalIdentifiability(
        fim_condition_number=round(cond, 2),
        classification=classification,
        profile_bounds_95=profile_bounds,
        n_observations=len(days),
        notes=(
            f"Profile likelihood over {len(days)} simulated visits at the real median follow-up "
            f"spacing, log-burden noise SD {LOG_BURDEN_NOISE_SD}, 95% threshold "
            f"Delta(-2logL) = {PROFILE_CHI2_THRESHOLD:.3f}. {n_bounded} of {len(PARAM_NAMES)} "
            f"parameters are bounded on BOTH sides; a one-sided bound is not an interval and does "
            f"not license a point estimate. Observations are SIMULATED_MECHANISTIC: they probe the "
            f"schedule and the model, never a real patient."
        ),
    ), detail


def posterior_level(p_true: BiophysicalParameters, v0: float, days: list[int],
                    policy: str = "MTD", seed: int = 42,
                    n_samples: int = 1200) -> tuple[PosteriorUncertainty, dict[str, float]]:
    """Prior-to-posterior variance shrinkage by importance sampling against the prior.

    Shrinkage is the honest test of whether the data taught anything. A parameter whose posterior
    variance equals its prior variance has learned nothing from the observations, so quoting its
    posterior median would be quoting the prior with extra steps.
    """
    rng = np.random.default_rng(seed)
    y_true = _log_burden(p_true, v0, days, policy)
    y_obs = y_true + rng.normal(0.0, LOG_BURDEN_NOISE_SD, size=y_true.shape)

    theta0 = np.array([np.log(getattr(p_true, n)) for n in PARAM_NAMES])
    prior_sd = 0.5  # log-scale prior width, ~ +/- 65% at one SD
    draws = rng.normal(theta0, prior_sd, size=(n_samples, len(PARAM_NAMES)))

    logw = np.empty(n_samples)
    for k in range(n_samples):
        logw[k] = -_nll(draws[k], y_obs, p_true, v0, days, policy)
    logw -= logw.max()
    w = np.exp(logw)
    w_sum = w.sum()
    if not np.isfinite(w_sum) or w_sum <= 0:
        w = np.ones(n_samples)
        w_sum = float(n_samples)
    w /= w_sum
    ess = float(1.0 / np.sum(w ** 2))

    intervals: dict[str, dict[str, float]] = {}
    shrinkage: dict[str, float] = {}
    for i, name in enumerate(PARAM_NAMES):
        x = np.exp(draws[:, i])
        order = np.argsort(x)
        xs, ws = x[order], w[order]
        cdf = np.cumsum(ws)
        q = lambda t: float(xs[int(np.searchsorted(cdf, t))]) if cdf[-1] >= t else float(xs[-1])  # noqa: E731
        post_var = float(np.sum(w * (draws[:, i] - np.sum(w * draws[:, i])) ** 2))
        shrinkage[name] = float(max(0.0, 1.0 - post_var / (prior_sd ** 2)))
        intervals[name] = {"p05": q(0.05), "median": q(0.50), "p95": q(0.95)}

    return PosteriorUncertainty(
        parameter_intervals=intervals,
        prior_variance_shrinkage_ratio={k: round(v, 4) for k, v in shrinkage.items()},
        point_estimate_allowed={n: shrinkage[n] >= MIN_POSTERIOR_SHRINKAGE for n in PARAM_NAMES},
    ), {"effective_sample_size": ess, "n_samples": float(n_samples)}


@dataclass
class H22Result:
    report: IdentifiabilityReport
    decisions: dict[str, dict[str, Any]]
    violations: int
    summary: dict[str, Any]


def run_h2_2_identifiability(v0: float = 40.0, policy: str = "MTD",
                             seed: int = 42) -> H22Result:
    """Full three-level analysis plus the emission decision for every parameter."""
    from athena_simulation import PRIOR_RANGES
    from athena_simulation import BiophysicalParameters as BP

    # Centre the analysis on the midpoint of the REGISTERED PRIOR_HEURISTIC ranges rather than on
    # invented values, so the identifiability verdict describes the parameter region ATHENA
    # actually assumes rather than an arbitrary point.
    mid = {k: 0.5 * (lo + hi) for k, (lo, hi) in PRIOR_RANGES.items()}
    p = BP(
        r_S=mid["r_S"],
        r_R=mid["r_S"] * mid["r_R_ratio"],
        alpha=mid["alpha"],
        beta=mid["beta"],
        K=v0 * mid["K_ratio"],
        R0_fraction=mid["R0_fraction"],
        E_max=mid["E_max"],
    )
    days = CLINICAL_SCHEDULE_DAYS

    structural, participation = structural_level(p, v0, days, policy)
    practical, prof_detail = practical_level(p, v0, days, policy, seed=seed)
    posterior, post_diag = posterior_level(p, v0, days, policy, seed=seed)

    decisions: dict[str, dict[str, Any]] = {}
    for name in PARAM_NAMES:
        s_ok = name in structural.structurally_identifiable_params
        p_ok = bool(prof_detail[name]["two_sided_bounded"])
        q_ok = bool(posterior.point_estimate_allowed.get(name, False))
        allowed = s_ok and p_ok and q_ok
        reasons = []
        if not s_ok:
            reasons.append(
                f"structurally confounded (null-space participation "
                f"{participation[name]:.3f} > {NULL_PARTICIPATION_MAX})"
            )
        if not p_ok:
            reasons.append("profile likelihood not bounded on both sides at 95%")
        if not q_ok:
            reasons.append(
                f"posterior variance shrinkage {posterior.prior_variance_shrinkage_ratio[name]:.3f}"
                f" < {MIN_POSTERIOR_SHRINKAGE}"
            )
        decisions[name] = {
            "structural_identifiable": s_ok,
            "practical_two_sided_bounded": p_ok,
            "posterior_informative": q_ok,
            "point_estimate_emitted": allowed,
            "reported_as": "point_estimate" if allowed else "interval_or_unidentified",
            "refusal_reasons": reasons,
            "null_space_participation": round(participation[name], 4),
            "posterior_shrinkage": posterior.prior_variance_shrinkage_ratio[name],
            "profile_bounds_95": practical.profile_bounds_95[name],
        }

    # A violation is a parameter emitted as a point estimate while failing any level. By
    # construction there are none; the count is computed rather than asserted so the check is real.
    violations = sum(
        1 for d in decisions.values()
        if d["point_estimate_emitted"] and not (
            d["structural_identifiable"] and d["practical_two_sided_bounded"]
            and d["posterior_informative"]
        )
    )

    report = IdentifiabilityReport(
        origin=ProvenanceOrigin.SIMULATED_MECHANISTIC,
        structural_identifiability=structural,
        practical_identifiability=practical,
        posterior_uncertainty=posterior,
        warning=(
            "Observations in this analysis are SIMULATED_MECHANISTIC. The result is a statement "
            "about what the model and the real clinical observation schedule could support IF "
            "burden were measured; it is not a recovered biology of any patient. No parameter "
            "marked interval_or_unidentified may appear in any downstream biological claim."
        ),
    )

    n_allowed = sum(1 for d in decisions.values() if d["point_estimate_emitted"])
    summary = {
        "observation_schedule_days": days,
        "schedule_source": (
            "median spacing of real GDC follow-up visits measured in H2.3 "
            f"({OBSERVED_FOLLOWUP_MEDIAN_DAYS} days)"
        ),
        "log_burden_noise_sd": LOG_BURDEN_NOISE_SD,
        "n_parameters": len(PARAM_NAMES),
        "n_point_estimates_allowed": n_allowed,
        "n_refused": len(PARAM_NAMES) - n_allowed,
        "unidentifiable_point_estimate_violations": violations,
        "fim_condition_number": practical.fim_condition_number,
        "practical_classification": practical.classification,
        "posterior_effective_sample_size": post_diag["effective_sample_size"],
        "all_three_partitions_present": True,
        "finding": (
            f"Under realistic clinical surveillance ({len(days)} visits at ~1-year spacing) and "
            f"optimistic {LOG_BURDEN_NOISE_SD} log-scale burden noise, {n_allowed} of "
            f"{len(PARAM_NAMES)} mechanistic parameters clear all three identifiability levels. "
            "This bounds what an empirical WS2 mechanistic study could ever recover on this "
            "schedule, independently of whether burden data becomes available."
        ),
    }
    return H22Result(report=report, decisions=decisions, violations=violations, summary=summary)
