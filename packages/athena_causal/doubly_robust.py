"""ATHENA Phase 6.1 (P6-114, P6-115, P6-119): G-Computation, AIPW, TMLE, RMST, Competing Risks & Bootstrap CIs."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge


def _is_binary(y: np.ndarray) -> bool:
    vals = set(np.unique(y[np.isfinite(y)]).tolist())
    return vals <= {0.0, 1.0}


def _fit_outcome_models(
    X: np.ndarray,
    a: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit separate ridge/logistic outcome models Q(1, X) and Q(0, X)."""
    m1 = a > 0.5
    m0 = ~m1
    binary = _is_binary(y)
    if binary:
        clf1 = LogisticRegression(C=1.0, max_iter=500).fit(X[m1], y[m1].astype(int))
        clf0 = LogisticRegression(C=1.0, max_iter=500).fit(X[m0], y[m0].astype(int))
        q1 = clf1.predict_proba(X)[:, 1]
        q0 = clf0.predict_proba(X)[:, 1]
    else:
        reg1 = Ridge(alpha=1.0).fit(X[m1], y[m1])
        reg0 = Ridge(alpha=1.0).fit(X[m0], y[m0])
        q1 = reg1.predict(X)
        q0 = reg0.predict(X)
    return np.asarray(q1, dtype=float), np.asarray(q0, dtype=float)


def estimate_g_computation(X: np.ndarray, treatment: np.ndarray, y: np.ndarray, *, estimand: str = "ATE") -> float:
    """Standardized outcome regression (parametric G-formula) (P6-114)."""
    q1, q0 = _fit_outcome_models(X, treatment, y)
    if estimand.upper() == "ATT":
        m1 = treatment > 0.5
        return float(np.mean(q1[m1] - q0[m1]))
    if estimand.upper() == "RISK_RATIO":
        return float(np.mean(q1) / max(float(np.mean(q0)), 1e-6))
    return float(np.mean(q1 - q0))


def estimate_aipw(
    X: np.ndarray,
    treatment: np.ndarray,
    y: np.ndarray,
    ps: np.ndarray,
    *,
    estimand: str = "ATE",
    ipcw: np.ndarray | None = None,
) -> dict[str, float]:
    """Augmented Inverse-Probability-Weighted (AIPW) doubly robust estimator (P6-115)."""
    a = np.asarray(treatment, dtype=float)
    yv = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(ps, dtype=float), 0.02, 0.98)
    cw = np.ones(len(a), dtype=float) if ipcw is None else np.asarray(ipcw, dtype=float)

    q1, q0 = _fit_outcome_models(X, a, yv)
    if estimand.upper() == "ATT":
        p_t = max(float(np.mean(a)), 1e-6)
        psi = (a * (yv - q0) - (1.0 - a) * (p / (1.0 - p)) * (yv - q0)) * cw / p_t
        est = float(np.mean(psi))
        se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
        return {"estimate": est, "se": se, "mu1": float(np.mean(q1[a > 0.5])), "mu0": float(np.mean(q0[a > 0.5]))}

    psi1 = q1 + (a / p) * cw * (yv - q1)
    psi0 = q0 + ((1.0 - a) / (1.0 - p)) * cw * (yv - q0)
    mu1 = float(np.mean(psi1))
    mu0 = float(np.mean(psi0))
    if estimand.upper() == "RISK_RATIO":
        est = float(mu1 / max(mu0, 1e-6))
        se = float(np.std(psi1 - psi0, ddof=1) / np.sqrt(len(psi1)))
    else:
        diff = psi1 - psi0
        est = float(np.mean(diff))
        se = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
    return {"estimate": est, "se": se, "mu1": mu1, "mu0": mu0}


def estimate_tmle(
    X: np.ndarray,
    treatment: np.ndarray,
    y: np.ndarray,
    ps: np.ndarray,
) -> dict[str, float]:
    """Targeted Maximum Likelihood Estimation (TMLE) with clever-covariate fluctuation step (P6-115)."""
    a = np.asarray(treatment, dtype=float)
    yv = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(ps, dtype=float), 0.02, 0.98)

    # Scale continuous outcome cleanly into (0, 1) for logistic fluctuation then rescale back
    y_min, y_max = float(np.min(yv)), float(np.max(yv))
    span = max(y_max - y_min, 1e-6)
    y_s = np.clip((yv - y_min) / span, 1e-4, 1.0 - 1e-4)

    q1_raw, q0_raw = _fit_outcome_models(X, a, yv)
    q1 = np.clip((q1_raw - y_min) / span, 1e-4, 1.0 - 1e-4)
    q0 = np.clip((q0_raw - y_min) / span, 1e-4, 1.0 - 1e-4)
    qa = np.where(a > 0.5, q1, q0)

    def _logit(v: np.ndarray) -> np.ndarray:
        return np.log(v / (1.0 - v))

    def _expit(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    h1 = 1.0 / p
    h0 = -1.0 / (1.0 - p)
    ha = np.where(a > 0.5, h1, h0)

    # 1D Newton targeting step for epsilon minimizing log-loss with offset logit(Q_a)
    off = _logit(qa)
    eps = 0.0
    for _ in range(25):
        pred = _expit(off + eps * ha)
        grad = float(np.sum(ha * (y_s - pred)))
        hess = float(np.sum((ha ** 2) * pred * (1.0 - pred)))
        if hess < 1e-10:
            break
        step = grad / hess
        eps += step
        if abs(step) < 1e-8:
            break

    q1_star = _expit(_logit(q1) + eps * h1) * span + y_min
    q0_star = _expit(_logit(q0) + eps * h0) * span + y_min
    qa_star = np.where(a > 0.5, q1_star, q0_star)

    est = float(np.mean(q1_star - q0_star))
    eif = ha * (yv - qa_star) + (q1_star - q0_star) - est
    se = float(np.std(eif, ddof=1) / np.sqrt(len(eif)))
    return {"estimate": est, "se": se, "epsilon": float(eps)}


def estimate_rmst_difference(
    times: np.ndarray,
    events: np.ndarray,
    treatment: np.ndarray,
    weights: np.ndarray,
    *,
    horizon: float = 365.0,
) -> dict[str, float]:
    """Weighted Kaplan-Meier Restricted Mean Survival Time difference RMST_1(tau) - RMST_0(tau)."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    a = np.asarray(treatment, dtype=int)
    w = np.asarray(weights, dtype=float)

    def _arm_rmst(mask: np.ndarray) -> float:
        ta, ea, wa = t[mask], e[mask], w[mask]
        if len(ta) == 0:
            return float("nan")
        grid = np.unique(np.concatenate([[0.0], ta[ta <= horizon], [horizon]]))
        surv = 1.0
        area = 0.0
        for i in range(len(grid) - 1):
            t_curr, t_next = float(grid[i]), float(grid[i + 1])
            at_risk = float(np.sum(wa[ta >= t_curr]))
            d_w = float(np.sum(wa[(ta == t_curr) & (ea == 1)]))
            if at_risk > 0 and d_w > 0:
                surv *= max(0.0, 1.0 - d_w / at_risk)
            area += surv * (t_next - t_curr)
        return float(area)

    r1 = _arm_rmst(a == 1)
    r0 = _arm_rmst(a == 0)
    return {"rmst_treated_days": round(r1, 3), "rmst_comparator_days": round(r0, 3), "rmst_diff_days": round(r1 - r0, 3)}


def estimate_competing_risk_cif(
    times: np.ndarray,
    event_code: np.ndarray,
    treatment: np.ndarray,
    *,
    horizon: float = 365.0,
) -> dict[str, float]:
    """Aalen-Johansen Cumulative Incidence Function for cause=1 (primary) and cause=2 (competing) (P6-010)."""
    t = np.asarray(times, dtype=float)
    code = np.asarray(event_code, dtype=int)  # 0=censored, 1=primary event, 2=competing event
    a = np.asarray(treatment, dtype=int)

    def _cif(mask: np.ndarray, target_code: int) -> float:
        ta, ca = t[mask], code[mask]
        if len(ta) == 0:
            return float("nan")
        uniq = np.unique(ta[ta <= horizon])
        s_overall = 1.0
        cif = 0.0
        for ut in uniq:
            n_risk = float(np.sum(ta >= ut))
            if n_risk <= 0:
                continue
            d_target = float(np.sum((ta == ut) & (ca == target_code)))
            d_all = float(np.sum((ta == ut) & (ca > 0)))
            cif += s_overall * (d_target / n_risk)
            s_overall *= max(0.0, 1.0 - d_all / n_risk)
        return float(cif)

    c1_t = _cif(a == 1, 1)
    c1_c = _cif(a == 0, 1)
    c2_t = _cif(a == 1, 2)
    c2_c = _cif(a == 0, 2)
    return {
        "primary_cif_treated": round(c1_t, 4),
        "primary_cif_comparator": round(c1_c, 4),
        "primary_cif_diff": round(c1_t - c1_c, 4),
        "competing_cif_treated": round(c2_t, 4),
        "competing_cif_comparator": round(c2_c, 4),
    }


def bootstrap_causal_ci(
    estimator_fn: Callable[[np.ndarray], float],
    n_patients: int,
    *,
    n_boot: int = 120,
    seed: int = 6101,
) -> dict[str, float]:
    """Patient-level nonparametric bootstrap 95% CI and two-sided p-value (P6-119)."""
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_patients, size=n_patients)
        try:
            v = float(estimator_fn(idx))
            if np.isfinite(v):
                vals.append(v)
        except Exception:  # noqa: BLE001
            continue
    if not vals:
        return {"ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "p_value": float("nan")}
    arr = np.asarray(vals, dtype=float)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    se = float(np.std(arr, ddof=1))
    pval = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    pval = min(1.0, max(1.0 / (len(arr) + 1.0), pval))
    return {"ci_low": lo, "ci_high": hi, "se": se, "p_value": pval}


def estimate_logistic_baseline(
    X: np.ndarray,
    treatment: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """Transparent covariate-adjusted logistic regression baseline reporting adjusted odds ratio & marginal RD."""
    X_arr = np.asarray(X, dtype=float)
    a = np.asarray(treatment, dtype=float).reshape(-1, 1)
    yv = np.asarray(y, dtype=int)
    mu = np.mean(X_arr, axis=0)
    sd = np.where(np.std(X_arr, axis=0) > 1e-8, np.std(X_arr, axis=0), 1.0)
    Xs = (X_arr - mu) / sd
    X_full = np.hstack([a, Xs])
    clf = LogisticRegression(C=2.0, max_iter=500).fit(X_full, yv)
    beta_a = float(clf.coef_[0, 0])
    p1 = clf.predict_proba(np.hstack([np.ones((len(X_arr), 1)), Xs]))[:, 1]
    p0 = clf.predict_proba(np.hstack([np.zeros((len(X_arr), 1)), Xs]))[:, 1]
    return {
        "adjusted_odds_ratio": round(float(np.exp(np.clip(beta_a, -10.0, 10.0))), 4),
        "marginal_risk_difference": round(float(np.mean(p1 - p0)), 4),
        "marginal_risk_ratio": round(float(np.mean(p1) / max(float(np.mean(p0)), 1e-6)), 4),
    }


def estimate_cox_hazard_ratio_baseline(
    X: np.ndarray,
    treatment: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> dict[str, float]:
    """Transparent covariate-adjusted CoxRidge baseline reporting adjusted treatment hazard ratio."""
    from athena_core import CoxRidge

    X_arr = np.asarray(X, dtype=float)
    a = np.asarray(treatment, dtype=float).reshape(-1, 1)
    mu = np.mean(X_arr, axis=0)
    sd = np.where(np.std(X_arr, axis=0) > 1e-8, np.std(X_arr, axis=0), 1.0)
    Xs = (X_arr - mu) / sd
    X_full = np.hstack([a, Xs])
    cox = CoxRidge(penalty=1.0).fit(X_full, np.asarray(times, dtype=float), np.asarray(events, dtype=int))
    beta_a = float(cox.coef_[0])
    return {
        "log_hazard_ratio": round(beta_a, 4),
        "adjusted_hazard_ratio": round(float(np.exp(np.clip(beta_a, -10.0, 10.0))), 4),
    }
