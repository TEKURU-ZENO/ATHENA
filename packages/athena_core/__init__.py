"""ATHENA Core: survival statistics, model comparison, PH diagnostics, and conformal prediction.

- `CoxRidge`: L2-penalised Cox proportional-hazards model (Breslow ties), fitted with L-BFGS,
  plus Breslow baseline cumulative hazard H_0(t) for calibrated survival probability prediction.
- `concordance_index`: Harrell's C-index for right-censored data.
- `uno_c_index`: Uno's IPCW concordance (Uno et al., Stat Med 2011), robust to heavy censoring.
- `time_dependent_auc`: Cumulative/dynamic IPCW time-dependent ROC-AUC (Uno et al. 2007).
- `integrated_brier_score`: Integrated Brier Score (Graf et al. 1999) on calibrated S(t|x) vs KM null.
- `proportional_hazards_diagnostic`: Schoenfeld residual correlation test for PH assumption.
- `bootstrap_ci` / `paired_bootstrap_difference`: percentile bootstrap CIs and paired Δ-tests.
- `WeightedSplitConformal`: split conformal quantile regression with optional non-exchangeable
  weights (Barber, Candes, Ramdas & Tibshirani, Ann. Statist. 2023).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


# ----------------------------------------------------------------------------- survival
def _risk_set_sums(time: np.ndarray, values: np.ndarray) -> np.ndarray:
    """For each i, sum of `values[j]` over j with time[j] >= time[i] (ties included). values: [n] or [n, p]."""
    order = np.argsort(-time, kind="mergesort")
    t_sorted = time[order]
    v_sorted = values[order]
    cums = np.cumsum(v_sorted, axis=0)
    _, start, counts = np.unique(-t_sorted, return_index=True, return_counts=True)
    last = np.empty(len(t_sorted), dtype=np.int64)
    for s, c in zip(start, counts):
        last[s:s + c] = s + c - 1
    sums_sorted = cums[last]
    out = np.empty_like(sums_sorted)
    out[order] = sums_sorted
    return out


class CoxRidge:
    def __init__(self, penalty: float = 1.0) -> None:
        self.penalty = penalty
        self.coef_: np.ndarray | None = None
        self.h0_times_: np.ndarray | None = None
        self.h0_cum_: np.ndarray | None = None

    def _nll_grad(self, beta: np.ndarray, X: np.ndarray, t: np.ndarray, e: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        shift = eta.max()
        w = np.exp(eta - shift)
        s0 = _risk_set_sums(t, w)
        s1 = _risk_set_sums(t, w[:, None] * X)
        ev = e.astype(bool)
        n_ev = max(1, int(ev.sum()))
        ll = np.sum(eta[ev] - shift - np.log(s0[ev]))
        grad_ll = np.sum(X[ev] - s1[ev] / s0[ev, None], axis=0)
        nll = -ll / n_ev + 0.5 * self.penalty * float(beta @ beta)
        grad = -grad_ll / n_ev + self.penalty * beta
        return float(nll), grad

    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> "CoxRidge":
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(time, dtype=np.float64)
        e = np.asarray(event, dtype=np.int64)
        beta0 = np.zeros(X.shape[1])
        res = minimize(self._nll_grad, beta0, args=(X, t, e), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.coef_ = res.x
        # Fit Breslow baseline cumulative hazard H_0(t) on the training set
        eta = X @ self.coef_
        w = np.exp(np.clip(eta, -20.0, 20.0))
        s0 = _risk_set_sums(t, w)
        ev_mask = e.astype(bool)
        ev_times = np.unique(t[ev_mask])
        h0_t, h0_c = [0.0], [0.0]
        cum = 0.0
        for ut in ev_times:
            at_ut = (t == ut) & ev_mask
            denom = float(s0[at_ut][0])
            cum += float(at_ut.sum()) / max(denom, 1e-12)
            h0_t.append(float(ut))
            h0_c.append(cum)
        self.h0_times_ = np.asarray(h0_t, dtype=np.float64)
        self.h0_cum_ = np.asarray(h0_c, dtype=np.float64)
        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.asarray(X, dtype=np.float64) @ self.coef_

    def partial_nll(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
        """Unpenalized average negative Cox partial log-likelihood for held-out penalty selection."""
        assert self.coef_ is not None
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(time, dtype=np.float64)
        e = np.asarray(event, dtype=np.int64)
        eta = np.clip(X @ self.coef_, -20.0, 20.0)
        shift = eta.max()
        w = np.exp(eta - shift)
        s0 = _risk_set_sums(t, w)
        ev = e.astype(bool)
        if not ev.any():
            return float("nan")
        ll = np.sum(eta[ev] - shift - np.log(np.maximum(s0[ev], 1e-12)))
        return float(-ll / int(ev.sum()))

    def predict_survival(self, X: np.ndarray, eval_times: np.ndarray) -> np.ndarray:
        """Predict survival probabilities S(t | X) of shape [n_samples, len(eval_times)]."""
        assert self.h0_times_ is not None and self.h0_cum_ is not None
        eta = np.clip(self.predict_risk(X), -20.0, 20.0)
        idx = np.searchsorted(self.h0_times_, eval_times, side="right") - 1
        idx = np.clip(idx, 0, len(self.h0_cum_) - 1)
        h0_at_times = self.h0_cum_[idx]
        return np.exp(-np.outer(np.exp(eta), h0_at_times))


def _km_censoring_curve(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimator G(t) = P(C > t) for the censoring distribution (ties handled cleanly)."""
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=bool)
    uniq_t = np.unique(t)
    surv = 1.0
    times_out = [0.0]
    surv_out = [1.0]
    for ut in uniq_t:
        at_risk = float((t >= ut).sum())
        n_cens = float(((t == ut) & (~e)).sum())
        if n_cens > 0 and at_risk > 0:
            surv *= max(0.0, 1.0 - n_cens / at_risk)
        times_out.append(float(ut))
        surv_out.append(surv)
    return np.asarray(times_out, dtype=np.float64), np.asarray(surv_out, dtype=np.float64)


def _eval_km(km_times: np.ndarray, km_surv: np.ndarray, q_times: np.ndarray, left_limit: bool = False, min_g: float = 0.05) -> np.ndarray:
    side = "left" if left_limit else "right"
    idx = np.searchsorted(km_times, q_times, side=side) - 1
    idx = np.clip(idx, 0, len(km_surv) - 1)
    return np.maximum(km_surv[idx], min_g)


def concordance_index(time: np.ndarray, risk: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C: among comparable pairs (i had event, t_i < t_j), fraction with risk_i > risk_j."""
    t = np.asarray(time, float)
    r = np.asarray(risk, float)
    e = np.asarray(event, bool)
    comparable = e[:, None] & (t[:, None] < t[None, :])
    n = comparable.sum()
    if n == 0:
        return float("nan")
    diff = r[:, None] - r[None, :]
    conc = ((diff > 0) & comparable).sum() + 0.5 * ((diff == 0) & comparable).sum()
    return float(conc / n)


def uno_c_index(
    time: np.ndarray,
    risk: np.ndarray,
    event: np.ndarray,
    tau: float | None = None,
) -> float:
    """Uno's IPCW concordance statistic (Uno et al., Statistics in Medicine 2011).

    Truncates comparison at tau (default: max time where KM censoring P(C > t) >= 0.15,
    preventing tail weight blow-up).
    """
    t = np.asarray(time, float)
    r = np.asarray(risk, float)
    e = np.asarray(event, bool)
    km_t, km_g = _km_censoring_curve(t, e)
    if tau is None:
        valid = km_t[km_g >= 0.15]
        tau = float(valid.max()) if len(valid) > 1 else float(np.percentile(t, 90))

    g_minus = _eval_km(km_t, km_g, t, left_limit=True, min_g=0.05)
    ev_in_tau = e & (t <= tau)
    comparable = ev_in_tau[:, None] & (t[:, None] < t[None, :])
    if not comparable.any():
        return float("nan")
    weights = (1.0 / (g_minus ** 2))[:, None] * comparable
    diff = r[:, None] - r[None, :]
    conc = np.where(diff > 0, weights, np.where(diff == 0, 0.5 * weights, 0.0)).sum()
    return float(conc / max(weights.sum(), 1e-12))


def time_dependent_auc(
    time: np.ndarray,
    risk: np.ndarray,
    event: np.ndarray,
    eval_times: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Cumulative/dynamic IPCW time-dependent ROC-AUC (Uno et al. 2007; Hung & Chiang 2010)."""
    t = np.asarray(time, float)
    r = np.asarray(risk, float)
    e = np.asarray(event, bool)
    km_t, km_g = _km_censoring_curve(t, e)
    g_minus = _eval_km(km_t, km_g, t, left_limit=True, min_g=0.05)

    if eval_times is None:
        eval_times = [365.25, 730.5, 1095.75]
    aucs: dict[str, float] = {}
    valid_aucs: list[float] = []
    for tau in eval_times:
        tau_f = float(tau)
        cases = e & (t <= tau_f)
        ctrls = t > tau_f
        if not cases.any() or not ctrls.any():
            continue
        w_case = 1.0 / g_minus[cases]
        r_case = r[cases][:, None]
        r_ctrl = r[ctrls][None, :]
        conc = (r_case > r_ctrl).astype(float) + 0.5 * (r_case == r_ctrl).astype(float)
        num = float((w_case[:, None] * conc).sum())
        den = float(w_case.sum() * ctrls.sum())
        auc = num / max(den, 1e-12)
        aucs[f"{int(round(tau_f))}d"] = round(auc, 4)
        valid_aucs.append(auc)

    return {
        "aucs": aucs,
        "iauc": round(float(np.mean(valid_aucs)), 4) if valid_aucs else None,
    }


def time_dependent_auc_with_ci(
    time: np.ndarray,
    risk: np.ndarray,
    event: np.ndarray,
    eval_times: list[float] | np.ndarray | None = None,
    n_boot: int = 300,
    seed: int = 0,
) -> dict[str, Any]:
    """IPCW time-dependent AUC and iAUC with patient-level percentile bootstrap 95% CIs."""
    t = np.asarray(time, float)
    r = np.asarray(risk, float)
    e = np.asarray(event, bool)
    ev_t = [365.25, 730.5, 1095.75] if eval_times is None else list(eval_times)
    base = time_dependent_auc(t, r, e, eval_times=ev_t)

    rng = np.random.default_rng(seed)
    boot_keys: dict[str, list[float]] = {k: [] for k in base["aucs"]}
    boot_iauc: list[float] = []
    n = len(t)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        res_b = time_dependent_auc(t[idx], r[idx], e[idx], eval_times=ev_t)
        for k in boot_keys:
            if k in res_b["aucs"]:
                boot_keys[k].append(res_b["aucs"][k])
        if res_b["iauc"] is not None:
            boot_iauc.append(res_b["iauc"])

    auc_ci = {
        k: (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4))
        for k, v in boot_keys.items() if len(v) >= 20
    }
    iauc_ci = (
        (round(float(np.percentile(boot_iauc, 2.5)), 4), round(float(np.percentile(boot_iauc, 97.5)), 4))
        if len(boot_iauc) >= 20 else None
    )
    return {
        "aucs": base["aucs"],
        "auc_ci95": auc_ci,
        "iauc": base["iauc"],
        "iauc_ci95": iauc_ci,
    }


def integrated_brier_score(
    time: np.ndarray,
    event: np.ndarray,
    surv_pred: np.ndarray,
    eval_times: np.ndarray,
) -> dict[str, Any]:
    """IPCW Integrated Brier Score (Graf et al. 1999) + Kaplan-Meier marginal reference.

    `surv_pred` must have shape [n_patients, len(eval_times)] containing predicted S(tau | x_i).
    """
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    eval_t = np.asarray(eval_times, float)
    assert surv_pred.shape == (len(t), len(eval_t))

    km_t, km_g = _km_censoring_curve(t, e)
    g_minus = _eval_km(km_t, km_g, t, left_limit=True, min_g=0.05)
    g_tau = _eval_km(km_t, km_g, eval_t, left_limit=False, min_g=0.05)

    # Marginal KM survival S_KM(t) on same data as null reference
    km_s_t, km_s_v = _km_censoring_curve(t, ~e)
    s_km_eval = _eval_km(km_s_t, km_s_v, eval_t, left_limit=False, min_g=0.0)

    bs_model, bs_null = [], []
    for m, tau in enumerate(eval_t):
        ev_before = e & (t <= tau)
        alive_after = t > tau
        w = np.where(ev_before, 1.0 / g_minus, np.where(alive_after, 1.0 / g_tau[m], 0.0))
        y_true = alive_after.astype(float)
        bs_m = float(np.mean(w * ((y_true - surv_pred[:, m]) ** 2)))
        bs_0 = float(np.mean(w * ((y_true - s_km_eval[m]) ** 2)))
        bs_model.append(bs_m)
        bs_null.append(bs_0)

    if len(eval_t) > 1 and eval_t[-1] > eval_t[0]:
        ibs = float(np.trapezoid(bs_model, eval_t) / (eval_t[-1] - eval_t[0]))
        ibs_null = float(np.trapezoid(bs_null, eval_t) / (eval_t[-1] - eval_t[0]))
    else:
        ibs = float(bs_model[0])
        ibs_null = float(bs_null[0])

    return {
        "integrated_brier_score": round(ibs, 4),
        "integrated_brier_km_null": round(ibs_null, 4),
        "brier_skill_score": round(1.0 - ibs / max(ibs_null, 1e-8), 4),
        "eval_times": [round(float(x), 1) for x in eval_t],
        "brier_curve": [round(float(x), 4) for x in bs_model],
    }


def paired_bootstrap_ibs_difference(
    time: np.ndarray,
    event: np.ndarray,
    surv_a: np.ndarray,
    surv_b: np.ndarray,
    eval_times: np.ndarray,
    n_boot: int = 800,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap test for IBS_A - IBS_B (negative means A has lower Brier prediction error)."""
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    obs_a = integrated_brier_score(t, e, surv_a, eval_times)["integrated_brier_score"]
    obs_b = integrated_brier_score(t, e, surv_b, eval_times)["integrated_brier_score"]
    res = paired_bootstrap_difference(
        lambda idx: integrated_brier_score(t[idx], e[idx], surv_a[idx], eval_times)["integrated_brier_score"],
        lambda idx: integrated_brier_score(t[idx], e[idx], surv_b[idx], eval_times)["integrated_brier_score"],
        len(t),
        n_boot=n_boot,
        seed=seed,
    )
    res["observed_a"] = obs_a
    res["observed_b"] = obs_b
    res["observed_difference"] = round(float(obs_a - obs_b), 4)
    return res


def survival_calibration_at_landmarks(
    time: np.ndarray,
    event: np.ndarray,
    surv_pred: np.ndarray,
    landmarks: list[float] | np.ndarray = (365.25, 730.5, 1095.75),
    n_bins: int = 4,
) -> dict[str, Any]:
    """Evaluate IPCW logistic calibration intercept/slope and quartile KM calibration curves at landmarks."""
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    lm_arr = np.asarray(landmarks, float)
    assert surv_pred.shape == (len(t), len(lm_arr))

    km_t, km_g = _km_censoring_curve(t, e)
    g_minus = _eval_km(km_t, km_g, t, left_limit=True, min_g=0.05)
    g_tau = _eval_km(km_t, km_g, lm_arr, left_limit=False, min_g=0.05)

    out: dict[str, Any] = {}
    for m, tau in enumerate(lm_arr):
        s_hat = np.clip(surv_pred[:, m], 1e-4, 1.0 - 1e-4)
        p_hat = 1.0 - s_hat
        logit_p = np.log(p_hat / (1.0 - p_hat))

        ev_by_tau = e & (t <= tau)
        alive_after = t > tau
        known = ev_by_tau | alive_after
        if ev_by_tau.sum() < 4 or alive_after.sum() < 4:
            out[f"{int(round(tau))}d"] = {"available": False, "n_events_by_tau": int(ev_by_tau.sum()), "n_alive_after": int(alive_after.sum())}
            continue

        y_k = ev_by_tau[known].astype(float)
        w_k = np.where(ev_by_tau[known], 1.0 / g_minus[known], 1.0 / g_tau[m])
        w_k = w_k / np.mean(w_k)
        z_k = logit_p[known]

        def _w_logloss(params: np.ndarray) -> float:
            a, b = params
            lin = np.clip(a + b * z_k, -15.0, 15.0)
            prob = 1.0 / (1.0 + np.exp(-lin))
            loss = -np.mean(w_k * (y_k * np.log(prob + 1e-12) + (1.0 - y_k) * np.log(1.0 - prob + 1e-12)))
            return float(loss + 1e-5 * (a ** 2 + b ** 2))

        opt = minimize(_w_logloss, np.array([0.0, 1.0]), method="L-BFGS-B")
        cal_int, cal_slope = float(opt.x[0]), float(opt.x[1])

        # Calibration-in-the-large intercept (fixing slope = 1.0)
        opt_cil = minimize(
            lambda a_arr: float(np.mean(w_k * (
                -y_k * np.log(1.0 / (1.0 + np.exp(-np.clip(a_arr[0] + z_k, -15.0, 15.0))) + 1e-12)
                - (1.0 - y_k) * np.log(1.0 - 1.0 / (1.0 + np.exp(-np.clip(a_arr[0] + z_k, -15.0, 15.0))) + 1e-12)
            ))),
            np.array([0.0]),
            method="L-BFGS-B",
        )
        cil_intercept = float(opt_cil.x[0])

        # Overall KM observed survival at tau
        km_s_t, km_s_v = _km_censoring_curve(t, ~e)
        km_obs_all = float(_eval_km(km_s_t, km_s_v, np.array([tau]), left_limit=False, min_g=0.0)[0])
        oe_ratio = (1.0 - km_obs_all) / max(1.0 - float(s_hat.mean()), 1e-6)

        # Quantile bins (quartiles) comparing predicted survival vs within-bin KM observed survival
        qs = np.quantile(s_hat, np.linspace(0.0, 1.0, n_bins + 1))
        bins = []
        for b_idx in range(n_bins):
            lo, hi = qs[b_idx], qs[b_idx + 1]
            in_bin = (s_hat >= lo) & (s_hat <= hi if b_idx == n_bins - 1 else s_hat < hi)
            if in_bin.sum() < 3:
                continue
            bt, bv = _km_censoring_curve(t[in_bin], ~e[in_bin])
            km_b = float(_eval_km(bt, bv, np.array([tau]), left_limit=False, min_g=0.0)[0])
            bins.append({
                "bin": b_idx + 1,
                "n": int(in_bin.sum()),
                "pred_surv_mean": round(float(s_hat[in_bin].mean()), 4),
                "km_obs_surv": round(km_b, 4),
            })

        out[f"{int(round(tau))}d"] = {
            "available": True,
            "n_events_by_tau": int(ev_by_tau.sum()),
            "n_alive_after": int(alive_after.sum()),
            "calibration_in_the_large_intercept": round(cil_intercept, 4),
            "observed_expected_event_ratio": round(float(oe_ratio), 4),
            "calibration_intercept": round(cal_int, 4),
            "calibration_slope": round(cal_slope, 4),
            "mean_pred_surv": round(float(s_hat.mean()), 4),
            "km_obs_surv": round(km_obs_all, 4),
            "quantile_bins": bins,
        }
    return out


def proportional_hazards_diagnostic(
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    model: CoxRidge,
    feature_names: list[str],
) -> dict[str, Any]:
    """Exploratory Schoenfeld residual correlation with rank(event_time).

    Reports unadjusted and Bonferroni-adjusted p-values. Not equivalent to a full
    Grambsch-Therneau scaled global score test; absence of correlation does not establish PH.
    """
    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=bool)
    eta = np.clip(model.predict_risk(X), -20.0, 20.0)
    w = np.exp(eta)

    s0 = _risk_set_sums(t, w)
    s1 = _risk_set_sums(t, w[:, None] * X)
    ex_bar = s1 / np.maximum(s0[:, None], 1e-12)

    ev_idx = np.where(e)[0]
    if len(ev_idx) < 10:
        return {"n_events": int(len(ev_idx)), "note": "too few events for PH check", "covariates": []}

    t_ev = t[ev_idx]
    schoenfeld = X[ev_idx] - ex_bar[ev_idx]
    ranks = np.argsort(np.argsort(t_ev)).astype(np.float64)
    ranks_c = ranks - ranks.mean()
    rank_norm = float(np.sqrt(np.sum(ranks_c ** 2)))

    raw_covs = []
    n_active = 0
    for j, name in enumerate(feature_names):
        col = schoenfeld[:, j]
        col_c = col - col.mean()
        denom = rank_norm * float(np.sqrt(np.sum(col_c ** 2)))
        if denom < 1e-12:
            rho, p_val, active = 0.0, 1.0, False
        else:
            rho = float(np.sum(col_c * ranks_c) / denom)
            z = rho * math.sqrt(max(1, len(ev_idx) - 2) / max(1e-8, 1.0 - rho ** 2))
            p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
            active = True
            n_active += 1
        raw_covs.append((name, j, rho, p_val, active))

    covs = []
    n_unadj, n_bonf = 0, 0
    for name, j, rho, p_val, active in raw_covs:
        p_bonf = min(1.0, p_val * max(1, n_active)) if active else 1.0
        unadj_hit = active and p_val < 0.05
        bonf_hit = active and p_bonf < 0.05
        n_unadj += int(unadj_hit)
        n_bonf += int(bonf_hit)
        covs.append({
            "feature": name,
            "beta": round(float(model.coef_[j]), 4) if model.coef_ is not None else None,
            "schoenfeld_rho_rank_time": round(rho, 4),
            "p_value_unadjusted": round(p_val, 4),
            "p_value_bonferroni": round(p_bonf, 4),
            "unadjusted_p05": unadj_hit,
        })

    return {
        "diagnostic_type": "exploratory_unadjusted_schoenfeld_rank_correlation",
        "n_events": int(len(ev_idx)),
        "n_covariates_active": n_active,
        "n_unadjusted_p05": n_unadj,
        "n_bonferroni_p05": n_bonf,
        "any_unadjusted_correlation_detected": n_unadj > 0,
        "limitation_note": (
            "Exploratory unadjusted covariate-by-rank(event_time) Schoenfeld correlation only; "
            "not a full Grambsch-Therneau scaled global test, and small event subsets lack statistical power. "
            "Absence of correlation does not establish that proportional hazards hold."
        ),
        "covariates": covs,
    }


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, n_boot: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def paired_bootstrap_difference(
    stat_a: Callable[[np.ndarray], float],
    stat_b: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """Paired bootstrap test for stat_a - stat_b using shared patient-level resamples."""
    all_idx = np.arange(n)
    obs_a, obs_b = stat_a(all_idx), stat_b(all_idx)
    obs_diff = float(obs_a - obs_b) if (np.isfinite(obs_a) and np.isfinite(obs_b)) else float("nan")

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        va, vb = stat_a(idx), stat_b(idx)
        if np.isfinite(va) and np.isfinite(vb):
            diffs.append(va - vb)
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    if len(diffs_arr) == 0:
        return {"observed_difference": float("nan"), "n_boot": 0, "significant_at_005": False}

    lo, hi = np.percentile(diffs_arr, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    mean_d = float(np.mean(diffs_arr))
    p_one = float(np.mean(diffs_arr <= 0)) if mean_d >= 0 else float(np.mean(diffs_arr >= 0))
    p_val = min(1.0, 2.0 * p_one)
    return {
        "observed_a": round(float(obs_a), 4),
        "observed_b": round(float(obs_b), 4),
        "observed_difference": round(obs_diff, 4),
        "bootstrap_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_value_two_sided": round(p_val, 4),
        "n_boot": int(len(diffs_arr)),
        "significant_at_005": bool(p_val < 0.05),
    }


# ----------------------------------------------------------------------------- conformal
class WeightedSplitConformal:
    """Conformalised quantile regression (Romano et al. 2019) with optional temporal weights.

    Scores: s_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i)).
    Unweighted (lambda_temp=0): q_hat = ceil((n+1)(1-alpha))/n empirical quantile.
    Weighted: w_i = exp(-lambda_temp |t* - t_i|), normalised together with a unit test-point weight at +inf
    (Barber et al. 2023). If the weighted mass never reaches 1 - alpha, the interval is infinite.
    """

    def __init__(self, alpha: float = 0.10, lambda_temp: float = 0.0) -> None:
        self.alpha = alpha
        self.lambda_temp = lambda_temp
        self.scores = np.array([])
        self.times = np.array([])

    def fit(self, y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, times: np.ndarray | None = None) -> "WeightedSplitConformal":
        y, q_lo, q_hi = (np.asarray(a, float) for a in (y, q_lo, q_hi))
        self.scores = np.maximum(q_lo - y, y - q_hi)
        self.times = np.zeros_like(self.scores) if times is None else np.asarray(times, float)
        return self

    def quantile(self, t_star: float = 0.0) -> float:
        n = len(self.scores)
        if n == 0:
            return math.inf
        if self.lambda_temp <= 0.0:
            k = math.ceil((n + 1) * (1 - self.alpha))
            if k > n:
                return math.inf
            return float(np.sort(self.scores)[k - 1])
        w = np.exp(-self.lambda_temp * np.abs(t_star - self.times))
        w_norm = w / (w.sum() + 1.0)  # test point carries weight 1 at +inf
        order = np.argsort(self.scores)
        cum = np.cumsum(w_norm[order])
        idx = int(np.searchsorted(cum, 1 - self.alpha, side="left"))
        if idx >= n:
            return math.inf
        return float(self.scores[order][idx])

    def interval(self, q_lo: float, q_hi: float, t_star: float = 0.0) -> tuple[float, float]:
        q = self.quantile(t_star)
        return q_lo - q, q_hi + q

    def coverage(self, y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, times: np.ndarray | None = None) -> tuple[float, float]:
        covered, widths = 0, []
        for i in range(len(y)):
            lo, hi = self.interval(float(q_lo[i]), float(q_hi[i]), 0.0 if times is None else float(times[i]))
            covered += int(lo <= y[i] <= hi)
            widths.append(hi - lo)
        return covered / max(1, len(y)), float(np.mean(widths))
