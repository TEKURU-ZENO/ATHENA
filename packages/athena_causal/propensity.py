"""ATHENA Phase 6.1 (P6-110, P6-116..P6-118): Propensity Scores, Covariate Balance (SMD), ESS & Positivity."""

from __future__ import annotations

from typing import Any

import numpy as np

from athena_causal import estimate_propensity


def fit_propensity_model(
    X: np.ndarray,
    treatment: np.ndarray,
    *,
    ridge: float = 1.0,
    clip_eps: float = 1e-4,
) -> dict[str, Any]:
    """Fit regularized logistic propensity P(A=1 | X) with explicit standardization."""
    X_arr = np.asarray(X, dtype=float)
    a_arr = np.asarray(treatment, dtype=float)
    mu = np.nanmean(X_arr, axis=0)
    sd = np.nanstd(X_arr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = np.where(np.isfinite(X_arr), (X_arr - mu) / sd, 0.0)
    ps_raw = estimate_propensity(Xs, a_arr, ridge=ridge)
    ps = np.clip(ps_raw, clip_eps, 1.0 - clip_eps)
    return {
        "propensity": ps,
        "ps_min": float(np.min(ps)),
        "ps_max": float(np.max(ps)),
        "treated_mean_ps": float(np.mean(ps[a_arr > 0.5])) if np.any(a_arr > 0.5) else float("nan"),
        "comparator_mean_ps": float(np.mean(ps[a_arr <= 0.5])) if np.any(a_arr <= 0.5) else float("nan"),
    }


def evaluate_propensity_overlap(
    ps: np.ndarray,
    treatment: np.ndarray,
    *,
    min_ps: float = 0.05,
    max_ps: float = 0.95,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Audit positivity violations, common-support range, and binned propensity histograms (P6-118)."""
    p = np.asarray(ps, dtype=float)
    a = np.asarray(treatment, dtype=int)
    p1 = p[a == 1]
    p0 = p[a == 0]
    if len(p1) == 0 or len(p0) == 0:
        return {
            "has_both_arms": False,
            "positivity_violations_count": int(len(p)),
            "violation_rate": 1.0,
            "common_support_range": [float("nan"), float("nan")],
            "positivity_ok": False,
            "histogram": [],
        }

    common_lo = max(float(np.min(p1)), float(np.min(p0)), min_ps)
    common_hi = min(float(np.max(p1)), float(np.max(p0)), max_ps)
    violations = (p < min_ps) | (p > max_ps) | (p < common_lo) | (p > common_hi)
    v_count = int(np.sum(violations))
    v_rate = float(v_count / max(len(p), 1))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    h1, _ = np.histogram(p1, bins=edges)
    h0, _ = np.histogram(p0, bins=edges)
    hist_rows = [
        {
            "bin_low": round(float(edges[i]), 2),
            "bin_high": round(float(edges[i + 1]), 2),
            "treated_count": int(h1[i]),
            "comparator_count": int(h0[i]),
        }
        for i in range(n_bins)
    ]

    return {
        "has_both_arms": True,
        "positivity_violations_count": v_count,
        "violation_rate": round(v_rate, 4),
        "common_support_range": [round(common_lo, 4), round(common_hi, 4)],
        "positivity_ok": bool(common_hi > common_lo and v_rate <= 0.25),
        "histogram": hist_rows,
    }


def compute_effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size ESS = (sum w)^2 / sum(w^2) (P6-117)."""
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    if len(w) == 0:
        return 0.0
    return float((np.sum(w) ** 2) / max(float(np.sum(w ** 2)), 1e-12))


def compute_covariate_balance_smd(
    X: np.ndarray,
    treatment: np.ndarray,
    feature_names: list[str],
    *,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute weighted Standardized Mean Differences (SMD) for every baseline confounder (P6-116)."""
    X_arr = np.asarray(X, dtype=float)
    a = np.asarray(treatment, dtype=int)
    w = np.ones(len(a), dtype=float) if weights is None else np.asarray(weights, dtype=float)

    m1 = a == 1
    m0 = a == 0
    out: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        x1, w1 = X_arr[m1, j], w[m1]
        x0, w0 = X_arr[m0, j], w[m0]
        v1 = np.isfinite(x1) & np.isfinite(w1) & (w1 > 0)
        v0 = np.isfinite(x0) & np.isfinite(w0) & (w0 > 0)
        if v1.sum() < 2 or v0.sum() < 2:
            out[name] = float("nan")
            continue
        x1, w1 = x1[v1], w1[v1]
        x0, w0 = x0[v0], w0[v0]
        mu1 = float(np.sum(w1 * x1) / max(np.sum(w1), 1e-12))
        mu0 = float(np.sum(w0 * x0) / max(np.sum(w0), 1e-12))
        var1 = float(np.sum(w1 * (x1 - mu1) ** 2) / max(np.sum(w1), 1e-12))
        var0 = float(np.sum(w0 * (x0 - mu0) ** 2) / max(np.sum(w0), 1e-12))
        pooled_sd = float(np.sqrt(max(0.5 * (var1 + var0), 1e-12)))
        out[name] = round(float((mu1 - mu0) / pooled_sd), 4)
    return out
