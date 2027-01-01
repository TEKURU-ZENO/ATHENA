"""ATHENA Phase 6.1 (P6-111..P6-113): Stabilized IPTW, Overlap Weighting & IPCW Censoring Weights."""

from __future__ import annotations

import numpy as np


def compute_iptw_weights(
    treatment: np.ndarray,
    ps: np.ndarray,
    *,
    estimand: str = "ATE",
    stabilized: bool = True,
    truncate_quantile: float | None = 0.99,
) -> np.ndarray:
    """Compute stabilized or unstabilized IPTW weights for ATE or ATT (P6-112)."""
    a = np.asarray(treatment, dtype=float)
    p = np.clip(np.asarray(ps, dtype=float), 1e-3, 1.0 - 1e-3)
    p_marg = float(np.clip(np.mean(a), 1e-3, 1.0 - 1e-3))

    if estimand.upper() == "ATT":
        w = np.where(a > 0.5, 1.0, p / (1.0 - p))
    else:
        if stabilized:
            w = np.where(a > 0.5, p_marg / p, (1.0 - p_marg) / (1.0 - p))
        else:
            w = np.where(a > 0.5, 1.0 / p, 1.0 / (1.0 - p))

    if truncate_quantile is not None and 0.5 < truncate_quantile < 1.0:
        cap = float(np.quantile(w, truncate_quantile))
        w = np.minimum(w, cap)
    return w


def compute_overlap_weights(treatment: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """Li-Morgan-Zaslavsky overlap weights: w = (1 - e(x)) for treated, e(x) for comparator (P6-111).

    Achieves exact balance on included linear covariates and smoothly downweights extreme propensities.
    """
    a = np.asarray(treatment, dtype=float)
    p = np.clip(np.asarray(ps, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.where(a > 0.5, 1.0 - p, p)


def compute_ipcw_weights(
    times: np.ndarray,
    events: np.ndarray,
    *,
    horizon: float,
    min_surv_c: float = 0.10,
) -> np.ndarray:
    """Kaplan-Meier Inverse-Probability-of-Censoring Weights G(min(T, tau))^-1 (P6-113)."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    # Censoring indicator: 1 if censored BEFORE horizon, 0 otherwise
    c_event = ((e == 0) & (t < horizon)).astype(int)

    order = np.argsort(t)
    t_sorted = t[order]
    c_sorted = c_event[order]
    uniq_t = np.unique(t_sorted)

    surv = 1.0
    km_t: list[float] = [0.0]
    km_s: list[float] = [1.0]
    for ut in uniq_t:
        at_risk = float(np.sum(t_sorted >= ut))
        n_c = float(np.sum((t_sorted == ut) & (c_sorted == 1)))
        if at_risk > 0 and n_c > 0:
            surv *= max(0.0, 1.0 - n_c / at_risk)
        km_t.append(float(ut))
        km_s.append(float(surv))

    km_t_arr = np.asarray(km_t)
    km_s_arr = np.asarray(km_s)
    eval_t = np.minimum(t, horizon)
    g_hat = np.interp(eval_t, km_t_arr, km_s_arr, left=1.0, right=km_s_arr[-1])
    g_hat = np.clip(g_hat, min_surv_c, 1.0)
    # Censored before horizon contribute 0 to complete-case horizon target; uncensored/past-horizon weighted by 1/G
    observed_at_h = (e == 1) | (t >= horizon)
    return np.where(observed_at_h, 1.0 / g_hat, 0.0)


def compute_propensity_matching_indices(
    treatment: np.ndarray,
    ps: np.ndarray,
    *,
    caliper_sd_mult: float = 0.20,
) -> dict[str, object]:
    """Greedy 1:1 nearest-neighbor caliper matching on logit propensity score (P6-111)."""
    a = np.asarray(treatment, dtype=int)
    p = np.clip(np.asarray(ps, dtype=float), 1e-4, 1.0 - 1e-4)
    logit_p = np.log(p / (1.0 - p))
    caliper = float(caliper_sd_mult * max(float(np.std(logit_p)), 1e-6))

    treated_idx = np.where(a == 1)[0]
    control_idx = list(np.where(a == 0)[0])
    used_controls: set[int] = set()
    matched_t: list[int] = []
    matched_c: list[int] = []

    for ti in treated_idx:
        best_ci = -1
        best_dist = float("inf")
        for ci in control_idx:
            if ci in used_controls:
                continue
            d = abs(float(logit_p[ti] - logit_p[ci]))
            if d <= caliper and d < best_dist:
                best_dist = d
                best_ci = int(ci)
        if best_ci >= 0:
            used_controls.add(best_ci)
            matched_t.append(int(ti))
            matched_c.append(best_ci)

    return {
        "caliper_logit": round(caliper, 4),
        "n_matched_pairs": len(matched_t),
        "match_rate_treated": round(len(matched_t) / max(len(treated_idx), 1), 4),
        "matched_treated_indices": matched_t,
        "matched_comparator_indices": matched_c,
    }
