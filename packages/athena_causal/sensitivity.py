"""ATHENA Phase 6.1 (P6-120..P6-122): Unmeasured-Confounding Sensitivity (E-value, Gamma Tipping Point & Negative Controls)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from athena_causal import marginal_sensitivity_tipping_point


def compute_e_value(risk_ratio: float, *, ci_bound_toward_null: float | None = None) -> dict[str, float]:
    """VanderWeele & Ding (2017) E-value quantifying minimum confounder strength to explain away an RR (P6-120)."""
    def _e(rr: float) -> float:
        if not np.isfinite(rr) or rr <= 0:
            return 1.0
        r = rr if rr >= 1.0 else (1.0 / rr)
        if r <= 1.0:
            return 1.0
        return float(r + math.sqrt(r * (r - 1.0)))

    e_pt = _e(risk_ratio)
    if ci_bound_toward_null is None:
        e_ci = 1.0
    else:
        if (risk_ratio >= 1.0 and ci_bound_toward_null <= 1.0) or (risk_ratio < 1.0 and ci_bound_toward_null >= 1.0):
            e_ci = 1.0
        else:
            e_ci = _e(ci_bound_toward_null)
    return {"e_value_point": round(e_pt, 4), "e_value_ci": round(e_ci, 4)}


def run_tipping_point_analysis(
    y: np.ndarray,
    treatment: np.ndarray,
    ps: np.ndarray,
    *,
    n_boot: int = 150,
    seed: int = 6122,
) -> dict[str, Any]:
    """Unmeasured-confounding tipping-point sweep via Tan's marginal sensitivity model (P6-122)."""
    return marginal_sensitivity_tipping_point(
        np.asarray(y, dtype=float),
        np.asarray(treatment, dtype=int),
        np.asarray(ps, dtype=float),
        n_boot=n_boot,
        seed=seed,
    )


def run_negative_control_check(
    treatment: np.ndarray,
    negative_control_outcome: np.ndarray,
    weights: np.ndarray,
    *,
    n_boot: int = 150,
    seed: int = 6121,
) -> dict[str, Any]:
    """Test whether weighted treatment shows a spurious effect on a negative-control outcome (P6-121).

    Under unconfoundedness, the weighted effect on a negative-control outcome must be consistent with zero
    (95% bootstrap CI includes 0.0).
    """
    a = np.asarray(treatment, dtype=float)
    nco = np.asarray(negative_control_outcome, dtype=float)
    w = np.asarray(weights, dtype=float)

    def _diff(idx: np.ndarray) -> float:
        ai, yi, wi = a[idx], nco[idx], w[idx]
        m1 = ai > 0.5
        m0 = ~m1
        if m1.sum() < 3 or m0.sum() < 3:
            return float("nan")
        mu1 = float(np.sum(wi[m1] * yi[m1]) / max(np.sum(wi[m1]), 1e-12))
        mu0 = float(np.sum(wi[m0] * yi[m0]) / max(np.sum(wi[m0]), 1e-12))
        return mu1 - mu0

    pt = _diff(np.arange(len(a)))
    rng = np.random.default_rng(seed)
    boots = [v for _ in range(n_boot) if np.isfinite(v := _diff(rng.integers(0, len(a), size=len(a))))]
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (float("nan"), float("nan"))
    passed = bool(np.isfinite(lo) and np.isfinite(hi) and lo <= 0.0 <= hi)
    return {
        "negative_control_effect": round(pt, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "passed": passed,
        "interpretation": (
            "PASS: negative-control CI covers 0 (no detected residual confounding signature)."
            if passed
            else "FAIL: spurious effect detected on negative-control outcome (residual confounding suspected)."
        ),
    }


def run_negative_control_exposure_check(
    negative_control_exposure: np.ndarray,
    outcome: np.ndarray,
    weights: np.ndarray,
    *,
    n_boot: int = 150,
    seed: int = 6123,
) -> dict[str, Any]:
    """Test whether a known-null negative-control exposure shows a spurious association with outcome (P6-121)."""
    res = run_negative_control_check(
        negative_control_exposure, outcome, weights, n_boot=n_boot, seed=seed
    )
    return {
        "negative_control_exposure_effect": res["negative_control_effect"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "passed": res["passed"],
        "interpretation": (
            "PASS: negative-control exposure CI covers 0 (consistent with no residual confounding on exposure)."
            if res["passed"]
            else "FAIL: negative-control exposure associated with outcome (residual confounding suspected)."
        ),
    }
