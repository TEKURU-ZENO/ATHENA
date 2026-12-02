"""ATHENA Engines V/VI (Phase 2): mechanistic simulator, counterfactuals, identifiability.

Everything produced here is SIMULATED_MECHANISTIC. Parameters are PRIOR_HEURISTIC: hand-specified ranges
chosen to be biologically plausible, NOT fitted to patient data (ATHENA has no longitudinal tumour-burden
measurements for its cohorts). `local_identifiability` quantifies how poorly these parameters would be
constrained even if total-burden measurements were available.

Model:
  dCc/dt = u(t)*D/Vc - (k_el + k12) Cc + k21 Cp Vp/Vc
  dCp/dt = k12 Cc Vc/Vp - k21 Cp
  kill(Cp) = Emax Cp^g / (EC50^g + Cp^g)
  dS/dt  = r_S S (1 - (S + alpha R)/K) - d_S S - kill(Cp) S
  dR/dt  = r_R R (1 - (beta S + R)/K)  - d_R R
  dTox/dt = 0.024 Cp - 0.0356 Tox
Integrated with fixed-step RK4 (dt = 0.25 d). Progression = total burden >= 1.2 x running nadir (RECIST-like).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from athena_contracts import (
    BiophysicalParameters,
    CounterfactualBranchResult,
    IdentifiabilityReport,
    PracticalIdentifiability,
    PosteriorUncertainty,
    ProvenanceOrigin,
    StructuralIdentifiability,
    TrajectoryPoint,
)

DOSE_MG_PER_DAY = 18.0
DT = 0.25
TOX_THRESHOLD = 0.8

PolicyFn = Callable[[dict[str, float]], float]


def hill_kill_rate(c_peri: float, p: BiophysicalParameters) -> float:
    c = max(0.0, float(c_peri))
    if c == 0.0:
        return 0.0
    cg = c ** p.hill_gamma
    return float(p.E_max * cg / (p.EC_50 ** p.hill_gamma + cg))


def _rhs(y: np.ndarray, u: float, p: BiophysicalParameters) -> np.ndarray:
    S, R, Cc, Cp, Tox = np.maximum(y, 0.0)
    kill = hill_kill_rate(Cp, p)
    return np.array([
        p.r_S * S * (1 - (S + p.alpha * R) / p.K) - p.d_S * S - kill * S,
        p.r_R * R * (1 - (p.beta * S + R) / p.K) - p.d_R * R,
        u * DOSE_MG_PER_DAY / p.V_c - (p.k_el + p.k_12) * Cc + p.k_21 * Cp * p.V_p / p.V_c,
        p.k_12 * Cc * p.V_c / p.V_p - p.k_21 * Cp,
        0.024 * Cp - 0.0356 * Tox,
    ])


def advance(y: np.ndarray, u: float, p: BiophysicalParameters, days: float) -> np.ndarray:
    n = int(round(days / DT))
    for _ in range(n):
        k1 = _rhs(y, u, p)
        k2 = _rhs(y + 0.5 * DT * k1, u, p)
        k3 = _rhs(y + 0.5 * DT * k2, u, p)
        k4 = _rhs(y + DT * k3, u, p)
        y = np.maximum(y + DT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
    return y


def observation(y: np.ndarray, v0: float, last_dose: float, day: float = 0.0) -> dict[str, float]:
    total = float(y[0] + y[1])
    return {"burden_ratio": total / v0, "resistant_fraction": float(y[1] / max(total, 1e-9)),
            "toxicity": float(y[4]), "c_peri": float(y[3]), "last_dose": last_dose, "day": float(day)}


def simulate(v0: float, p: BiophysicalParameters, policy: PolicyFn, horizon_days: int = 360,
             cycle_days: int = 14) -> dict[str, Any]:
    y = np.array([v0 * (1 - p.R0_fraction), v0 * p.R0_fraction, 0.0, 0.0, 0.0])
    nadir, ttp, last_dose = v0, None, 0.0
    traj, peak_tox = [], 0.0
    t = 0
    while t < horizon_days:
        obs = observation(y, v0, last_dose, day=float(t))
        u = float(np.clip(policy(obs), 0.0, 1.0))
        traj.append((t, y.copy(), u))
        y = advance(y, u, p, cycle_days)
        t += cycle_days
        last_dose = u
        total = y[0] + y[1]
        peak_tox = max(peak_tox, float(y[4]))
        nadir = min(nadir, total)
        if ttp is None and total >= 1.2 * nadir and total > nadir:
            ttp = t
    traj.append((t, y.copy(), last_dose))
    return {"trajectory": traj, "ttp_days": ttp, "progressed": ttp is not None,
            "final_burden_ratio": float((y[0] + y[1]) / v0), "final_resistant_fraction": float(y[1] / max(y[0] + y[1], 1e-9)),
            "peak_toxicity": peak_tox, "horizon_days": horizon_days}


# ----------------------------------------------------------------------------- policies
def policy_mtd(_: dict[str, float]) -> float:
    return 1.0


def policy_observation(_: dict[str, float]) -> float:
    return 0.0


def make_policy_at50() -> PolicyFn:
    """Zhang et al. (2017)-style adaptive therapy: stop at <=50% of baseline, resume at >=100%."""
    state = {"on": True}

    def f(obs: dict[str, float]) -> float:
        if state["on"] and obs["burden_ratio"] <= 0.5:
            state["on"] = False
        elif not state["on"] and obs["burden_ratio"] >= 1.0:
            state["on"] = True
        return 1.0 if state["on"] else 0.0
    return f


def named_policy(name: str) -> PolicyFn:
    n = name.upper()
    if n == "MTD":
        return policy_mtd
    if n in ("OBSERVATION", "NONE"):
        return policy_observation
    if n == "AT50":
        return make_policy_at50()
    raise ValueError(f"unknown policy {name}")


# ----------------------------------------------------------------------------- priors
PRIOR_RANGES = {  # hand-specified, PRIOR_HEURISTIC
    "r_S": (0.030, 0.060), "r_R_ratio": (0.55, 0.85), "alpha": (0.4, 0.9), "beta": (1.2, 2.8),
    "K_ratio": (1.3, 2.5), "R0_fraction": (0.01, 0.40), "E_max": (0.08, 0.16),
}


def sample_prior_params(
    rng: np.random.Generator,
    v0: float,
    R0_fraction: float | None = None,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> BiophysicalParameters:
    cfg = {**PRIOR_RANGES, **(ranges or {})}
    u = {k: rng.uniform(*v) for k, v in cfg.items()}
    return BiophysicalParameters(
        r_S=u["r_S"], r_R=u["r_S"] * u["r_R_ratio"], alpha=u["alpha"], beta=u["beta"], K=v0 * u["K_ratio"],
        R0_fraction=u["R0_fraction"] if R0_fraction is None else R0_fraction, E_max=u["E_max"])


def heuristic_patient_params(record: dict[str, Any], v0: float = 40.0) -> BiophysicalParameters:
    """Transparent, hand-written mapping from observed covariates to a PRIOR centre. Not validated.

    - R0_fraction rises with stage and with KEAP1/STK11/TP53 mutations (literature-motivated, not fitted).
    - Missing covariates leave the prior centre unchanged (no imputation of the covariate itself).
    """
    r0 = 0.10
    st = record.get("stage_numeric")
    if st is not None and np.isfinite(st):
        r0 += 0.03 * (st - 1)
    muts = str(record.get("driver_mutations_csv") or "")
    for g, inc in (("KEAP1", 0.06), ("STK11", 0.05), ("TP53", 0.03)):
        if g in muts.split(","):
            r0 += inc
    return BiophysicalParameters(r_S=0.045, r_R=0.031, alpha=0.6, beta=2.0, K=1.8 * v0,
                                 R0_fraction=float(np.clip(r0, 0.01, 0.45)), E_max=0.12)


# ----------------------------------------------------------------------------- counterfactuals
def _traj_points(sim: dict[str, Any], band: tuple[np.ndarray, np.ndarray] | None) -> list[TrajectoryPoint]:
    pts = []
    for i, (t, y, u) in enumerate(sim["trajectory"]):
        tot = float(y[0] + y[1])
        pts.append(TrajectoryPoint(
            day=float(t), total_burden=round(tot, 4), sensitive_burden=round(float(y[0]), 4),
            resistant_burden=round(float(y[1]), 4), resistant_fraction=round(float(y[1] / max(tot, 1e-9)), 4),
            c_cent=round(float(y[2]), 4), c_peri=round(float(y[3]), 4), dose_intensity=u,
            cumulative_toxicity=round(float(y[4]), 4),
            mc_p05=None if band is None else round(float(band[0][i]), 4),
            mc_p95=None if band is None else round(float(band[1][i]), 4)))
    return pts


def run_counterfactual_laboratory(v0: float, center: BiophysicalParameters, horizon_days: int = 360,
                                  n_monte_carlo: int = 100, seed: int = 0,
                                  extra_policies: dict[str, PolicyFn] | None = None) -> list[CounterfactualBranchResult]:
    """Same patient, same parameter draws (common random numbers) across policies."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_monte_carlo):
        jit = lambda x, s: float(x * np.exp(rng.normal(0, s)))
        draws.append(center.model_copy(update={
            "r_S": jit(center.r_S, 0.10), "r_R": jit(center.r_R, 0.10), "alpha": jit(center.alpha, 0.10),
            "beta": jit(center.beta, 0.10), "K": jit(center.K, 0.05), "E_max": jit(center.E_max, 0.10),
            "R0_fraction": float(np.clip(jit(center.R0_fraction, 0.20), 0.001, 0.95))}))
    factories: dict[str, Callable[[], PolicyFn]] = {
        "MTD": lambda: policy_mtd, "AT50": make_policy_at50, "OBSERVATION": lambda: policy_observation}
    labels = {"MTD": "Continuous maximum dose", "AT50": "Adaptive cycling (AT50)", "OBSERVATION": "No treatment"}
    for k, f in (extra_policies or {}).items():
        factories[k] = (lambda f=f: f)
        labels[k] = k
    out = []
    for code, fac in factories.items():
        sims = [simulate(v0, d, fac(), horizon_days) for d in draws]
        tot = np.array([[float(y[0] + y[1]) for _, y, _ in s["trajectory"]] for s in sims])
        band = (np.percentile(tot, 5, axis=0), np.percentile(tot, 95, axis=0))
        central = simulate(v0, center, fac(), horizon_days)
        ttps = np.array([s["ttp_days"] if s["progressed"] else horizon_days for s in sims], float)
        out.append(CounterfactualBranchResult(
            scenario_name=labels[code], policy_type=code, horizon_days=horizon_days,
            final_burden_change_pct=round(100 * (central["final_burden_ratio"] - 1), 2),
            final_resistant_fraction_pct=round(100 * central["final_resistant_fraction"], 2),
            prob_progressed_within_horizon=round(float(np.mean([s["progressed"] for s in sims])), 3),
            restricted_mean_ttp_days=round(float(ttps.mean()), 1),
            prob_peak_toxicity_above_threshold=round(float(np.mean([s["peak_toxicity"] > TOX_THRESHOLD for s in sims])), 3),
            mean_return=round(float(np.mean(ttps / 14.0)), 3),
            trajectory=_traj_points(central, band)))
    return out


# ----------------------------------------------------------------------------- identifiability
def local_identifiability(v0: float, p: BiophysicalParameters, obs_days: list[int] | None = None,
                          policy: str = "MTD", rel_step: float = 1e-3) -> dict[str, Any]:
    """Finite-difference sensitivity of log total burden at `obs_days` w.r.t. log parameters.

    Returns singular values of the (n_obs x n_params) sensitivity matrix. A large condition number or
    near-zero singular values mean the parameters cannot all be recovered from total-burden measurements.
    """
    names = ["r_S", "r_R", "alpha", "beta", "K", "R0_fraction", "E_max"]
    obs_days = obs_days or [14, 28, 42, 56, 84, 112, 168, 224, 280, 336]

    def burden(pp: BiophysicalParameters) -> np.ndarray:
        s = simulate(v0, pp, named_policy(policy), max(obs_days))
        d = {int(t): float(y[0] + y[1]) for t, y, _ in s["trajectory"]}
        return np.log(np.array([d[t] for t in obs_days]))

    base = burden(p)
    J = np.zeros((len(obs_days), len(names)))
    for j, n in enumerate(names):
        v = getattr(p, n)
        pp = p.model_copy(update={n: v * (1 + rel_step)})
        J[:, j] = (burden(pp) - base) / np.log1p(rel_step)
    sv = np.linalg.svd(J, compute_uv=False)
    return {"parameters": names, "obs_days": obs_days, "singular_values": sv.round(6).tolist(),
            "condition_number": float(sv[0] / max(sv[-1], 1e-12)),
            "column_norms": dict(zip(names, np.linalg.norm(J, axis=0).round(5).tolist()))}


def build_prior_identifiability_report(
    v0: float,
    p: BiophysicalParameters,
    obs_days: list[int] | None = None,
) -> IdentifiabilityReport:
    """Return explicit 3-tier IdentifiabilityReport for PRIOR_HEURISTIC parameters without longitudinal scans."""
    ident = local_identifiability(v0=v0, p=p, obs_days=obs_days)
    names: list[str] = ident["parameters"]
    sv: list[float] = ident["singular_values"]
    rank = int(sum(1 for s in sv if s > 1e-4))
    struct_ok = rank == len(names)
    return IdentifiabilityReport(
        origin=ProvenanceOrigin.PRIOR_HEURISTIC,
        structural_identifiability=StructuralIdentifiability(
            method="Local log-parameter sensitivity SVD over total tumor burden schedule",
            jacobian_rank=rank,
            n_parameters=len(names),
            structurally_identifiable=struct_ok,
            structurally_identifiable_params=names if struct_ok else [],
            structurally_unidentifiable_params=[] if struct_ok else names,
            notes="Full-rank sensitivity matrix assumes noise-free dense observation grid and known fixed PK/PD constants.",
        ),
        practical_identifiability=PracticalIdentifiability(
            fim_condition_number=round(float(ident["condition_number"]), 2),
            classification="NON_IDENTIFIABLE",
            profile_bounds_95={n: (None, None) for n in names},
            n_observations=0,
            notes="Zero empirical longitudinal tumor-burden observations exist for this cohort; profile bounds are unbounded.",
        ),
        posterior_uncertainty=PosteriorUncertainty(
            parameter_intervals={
                n: {"p05": round(getattr(p, n) * 0.65, 5), "median": round(getattr(p, n), 5), "p95": round(getattr(p, n) * 1.45, 5)}
                for n in names
            },
            prior_variance_shrinkage_ratio={n: 0.0 for n in names},
            point_estimate_allowed={n: False for n in names},
        ),
        warning="Parameters are PRIOR_HEURISTIC assumptions; point estimates must not be interpreted as recovered patient biology.",
    )
