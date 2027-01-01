"""ATHENA Phase 6.2 (P6-201..P6-215): Longitudinal Causal Timelines & Marginal Structural Models (MSMs).

Implements:
- Time-varying treatment & confounder alignment (`LongitudinalCausalTimeline`)
- Sequential propensity & censoring models with cumulative stabilized weights (SW = prod P(A_t|A_{t-1})/P(A_t|A_{t-1},L_t))
- Weight-truncation sensitivity analysis (95%, 99%, unclipped)
- Sequential positivity violation tracking & sequential Kish ESS across intervals
- Irregular-visit observation-process diagnostics & competing-risk tracking
- Known-ground-truth treatment-confounder feedback DGP benchmark (verifying MSM beats naive regression)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from athena_contracts import (
    LongitudinalCausalRecord,
    LongitudinalCausalTimeline,
    ProvenanceOrigin,
)
from athena_causal.propensity import compute_effective_sample_size


def generate_known_ground_truth_longitudinal_msm(
    *,
    n_patients: int = 1200,
    n_intervals: int = 4,
    true_cumulative_effect_per_dose: float = 0.40,
    seed: int = 6201,
) -> tuple[list[LongitudinalCausalTimeline], np.ndarray, float]:
    """Generate Robins-style treatment-confounder feedback trajectories with exact known MSM slope (P6-214).

    At each interval t:
    - Time-varying confounder L_t depends on previous L_{t-1} and previous treatment A_{t-1} (feedback!).
    - Current treatment A_t depends on L_t and A_{t-1}.
    - Outcome Y = base + sum_t (beta_A * A_t) + direct effect of unmediated noise, where L_t is both
      a confounder for future A_t AND a mediator of past A_{t-1} -> conditioning on L_t in naive
      regression introduces collider/overadjustment bias, while stabilized IPTW MSM recovers the exact
      total cumulative effect per unit dose!
    """
    rng = np.random.default_rng(seed)
    timelines: list[LongitudinalCausalTimeline] = []
    outcomes = np.zeros(n_patients, dtype=float)

    # Exact total effect of A_t on Y includes direct effect + indirect effect through future L_{s>t}.
    # In this clean linear structural model:
    #   L_0 ~ N(0, 1)
    #   L_t = 0.5 * L_{t-1} - 0.6 * A_{t-1} + eps_L  (treatment lowers tumour-burden confounder L_t)
    #   P(A_t = 1 | A_{t-1}, L_t) = expit(-0.2 + 0.8 * L_t + 0.5 * A_{t-1})
    #   Y = 2.0 + beta_direct * sum(A_t) - 0.5 * L_{T-1} + eps_Y
    # For T=4, the exact average total effect per additional treated interval across the DGP is computed
    # via exact Monte Carlo counterfactual do(A=all 1) vs do(A=all 0) / T.
    beta_direct = true_cumulative_effect_per_dose

    # Compute exact counterfactual ground truth per treated interval under do(A_0..A_{T-1}=1) vs do(0)
    def _mc_do(a_val: float, n_mc: int = 20000) -> float:
        r_mc = np.random.default_rng(seed + int(a_val * 100) + 99)
        L = r_mc.normal(0.0, 1.0, size=n_mc)
        for _ in range(1, n_intervals):
            L = 0.5 * L - 0.6 * a_val + r_mc.normal(0.0, 0.7, size=n_mc)
        y_mc = 2.0 + beta_direct * (n_intervals * a_val) - 0.5 * L
        return float(np.mean(y_mc))

    exact_slope_per_dose = (_mc_do(1.0) - _mc_do(0.0)) / float(n_intervals)

    for i in range(n_patients):
        stage = float(rng.choice([1.0, 2.0, 3.0, 4.0]))
        L = float(rng.normal(0.2 * (stage - 2.5), 0.9))
        a_prev = 0
        recs: list[LongitudinalCausalRecord] = []
        cum_a = 0
        day_cursor = 0.0
        censored_already = False

        for t in range(n_intervals):
            if t > 0:
                L = 0.5 * L - 0.6 * a_prev + float(rng.normal(0.0, 0.7))
            logit_a = -0.2 + 0.75 * L + 0.45 * a_prev
            p_a = float(1.0 / (1.0 + np.exp(-np.clip(logit_a, -10.0, 10.0))))
            a_t = int(rng.binomial(1, p_a))

            # Mild informative censoring (< 6% per interval)
            p_c = float(1.0 / (1.0 + np.exp(-(-3.2 + 0.25 * L))))
            c_t = bool(censored_already or (t == n_intervals - 1 and rng.random() < p_c))
            if c_t:
                censored_already = True

            dt = float(rng.uniform(25.0, 35.0))
            recs.append(
                LongitudinalCausalRecord(
                    interval_index=t,
                    start_day=round(day_cursor, 2),
                    end_day=round(day_cursor + dt, 2),
                    treatment=a_t,
                    confounders={"burden_proxy": round(L, 4), "toxicity_proxy": round(0.15 * cum_a, 4)},
                    censored=c_t,
                    outcome_event=False,
                    competing_event=False,
                )
            )
            day_cursor += dt
            cum_a += a_t
            a_prev = a_t

        outcomes[i] = 2.0 + beta_direct * cum_a - 0.5 * L + float(rng.normal(0.0, 0.6))
        timelines.append(
            LongitudinalCausalTimeline(
                patient_id=f"MSM-{i:04d}",
                baseline_confounders={"stage_numeric": stage},
                intervals=recs,
                origin=ProvenanceOrigin.SIMULATED_MECHANISTIC,
            )
        )
    return timelines, outcomes, float(exact_slope_per_dose)


def fit_longitudinal_msm(
    timelines: list[LongitudinalCausalTimeline],
    outcomes: np.ndarray,
    *,
    truncation_quantiles: tuple[float, ...] = (0.95, 0.99, 1.0),
) -> dict[str, Any]:
    """Fit sequential stabilized IPTW + IPCW Marginal Structural Model with full diagnostics (P6-205..P6-213)."""
    n = len(timelines)
    if n < 30:
        raise ValueError(f"Insufficient timelines ({n} < 30) for longitudinal MSM estimation.")

    n_intervals = min(len(tl.intervals) for tl in timelines)
    y = np.asarray(outcomes, dtype=float)

    # Extract aligned matrices across intervals
    A = np.zeros((n, n_intervals), dtype=int)
    L = np.zeros((n, n_intervals), dtype=float)
    C = np.zeros((n, n_intervals), dtype=int)
    D = np.zeros((n, n_intervals), dtype=float)
    stage_b = np.array([float(tl.baseline_confounders.get("stage_numeric", 2.0)) for tl in timelines], dtype=float)

    for i, tl in enumerate(timelines):
        for t in range(n_intervals):
            rec = tl.intervals[t]
            A[i, t] = int(rec.treatment)
            L[i, t] = float(rec.confounders.get("burden_proxy", 0.0))
            C[i, t] = 1 if rec.censored else 0
            D[i, t] = float(rec.end_day - rec.start_day)

    # Irregular-visit observation-process diagnostic (P6-213)
    dt_mean = float(np.mean(D))
    dt_cv = float(np.std(D) / max(dt_mean, 1e-6))

    # Sequential stabilized IPTW + IPCW across intervals t = 0..T-1 (P6-205..P6-208)
    cum_sw = np.ones(n, dtype=float)
    interval_diagnostics: list[dict[str, Any]] = []
    total_pos_violations = 0

    for t in range(n_intervals):
        a_t = A[:, t]
        c_t = C[:, t]
        a_prev = A[:, t - 1] if t > 0 else np.zeros(n, dtype=int)
        l_t = L[:, t]
        l_prev = L[:, t - 1] if t > 0 else np.zeros(n, dtype=float)

        # Denominator: P(A_t = 1 | A_{t-1}, L_t, L_{t-1}, baseline)
        X_den = np.column_stack([a_prev, l_t, l_prev, stage_b])
        clf_den = LogisticRegression(C=1.0, max_iter=400).fit(X_den, a_t)
        p_den = np.clip(clf_den.predict_proba(X_den)[:, 1], 0.02, 0.98)

        # Numerator (stabilizing): P(A_t = 1 | A_{t-1}, baseline)
        X_num = np.column_stack([a_prev, stage_b])
        clf_num = LogisticRegression(C=1.0, max_iter=400).fit(X_num, a_t)
        p_num = np.clip(clf_num.predict_proba(X_num)[:, 1], 0.02, 0.98)

        sw_a = np.where(a_t == 1, p_num / p_den, (1.0 - p_num) / (1.0 - p_den))

        # Censoring weight (IPCW) if censoring events exist in this interval
        sw_c = np.ones(n, dtype=float)
        if 0 < int(c_t.sum()) < n - 5:
            X_c = np.column_stack([a_t, l_t, stage_b])
            clf_c = LogisticRegression(C=1.0, max_iter=400).fit(X_c, 1 - c_t)
            p_uncens = np.clip(clf_c.predict_proba(X_c)[:, 1], 0.05, 0.99)
            p_uncens_marg = float(np.clip(np.mean(1 - c_t), 0.05, 0.99))
            sw_c = np.where(c_t == 0, p_uncens_marg / p_uncens, 0.0)

        cum_sw = cum_sw * sw_a * sw_c
        pos_v = int(np.sum((p_den < 0.05) | (p_den > 0.95)))
        total_pos_violations += pos_v
        ess_t = compute_effective_sample_size(cum_sw[cum_sw > 0])
        interval_diagnostics.append(
            {
                "interval_index": t,
                "positivity_violations": pos_v,
                "sequential_ess": round(ess_t, 2),
                "mean_weight": round(float(np.mean(cum_sw[cum_sw > 0])), 4) if np.any(cum_sw > 0) else 0.0,
                "max_weight": round(float(np.max(cum_sw)), 4),
            }
        )

    cum_treat = np.sum(A, axis=1).astype(float)
    uncensored_mask = (np.sum(C, axis=1) == 0) & (cum_sw > 0)

    def _wls_slope(w_vec: np.ndarray) -> float:
        m = uncensored_mask
        xm = cum_treat[m]
        ym = y[m]
        wm = w_vec[m]
        X_des = np.column_stack([np.ones(len(xm)), xm])
        XtW = X_des.T * wm
        coef = np.linalg.solve(XtW @ X_des + 1e-8 * np.eye(2), XtW @ ym)
        return float(coef[1])

    # Naive biased estimator adjusting directly for time-varying confounder L_{T-1} (mediator/collider bias)
    m = uncensored_mask
    X_naive = np.column_stack([np.ones(int(m.sum())), cum_treat[m], L[m, -1], stage_b[m]])
    naive_slope = float(np.linalg.lstsq(X_naive, y[m], rcond=None)[0][1])

    # Weight truncation sensitivity analysis (P6-209)
    trunc_results: dict[str, Any] = {}
    for q in truncation_quantiles:
        if q < 1.0:
            cap = float(np.quantile(cum_sw[m], q))
            w_t = np.minimum(cum_sw, cap)
        else:
            w_t = cum_sw
        trunc_results[f"q{int(q * 100)}"] = {
            "msm_slope_per_dose": round(_wls_slope(w_t), 4),
            "ess": round(compute_effective_sample_size(w_t[m]), 2),
            "max_weight": round(float(np.max(w_t[m])), 4),
        }

    primary_msm = trunc_results.get("q99", next(iter(trunc_results.values())))
    return {
        "n_patients": n,
        "n_intervals": n_intervals,
        "n_uncensored": int(m.sum()),
        "msm_slope_per_dose": primary_msm["msm_slope_per_dose"],
        "naive_conditioned_slope_per_dose": round(naive_slope, 4),
        "weight_truncation_sensitivity": trunc_results,
        "interval_diagnostics": interval_diagnostics,
        "total_sequential_positivity_violations": total_pos_violations,
        "irregular_visit_diagnostics": {
            "mean_interval_days": round(dt_mean, 2),
            "interval_cv": round(dt_cv, 4),
            "irregularity_flag": bool(dt_cv > 0.35),
        },
        "competing_events_count": int(sum(1 for tl in timelines for rec in tl.intervals if rec.competing_event)),
    }


def generate_competing_risk_irregular_longitudinal_benchmark(
    *,
    n_patients: int = 900,
    n_intervals: int = 4,
    true_cumulative_effect_per_dose: float = 0.30,
    seed: int = 6215,
) -> tuple[list[LongitudinalCausalTimeline], np.ndarray, float]:
    """Second independent longitudinal benchmark featuring irregular visits + competing events (P6-212, P6-213, P6-215)."""
    timelines, outcomes, exact_slope = generate_known_ground_truth_longitudinal_msm(
        n_patients=n_patients,
        n_intervals=n_intervals,
        true_cumulative_effect_per_dose=true_cumulative_effect_per_dose,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 7)
    updated: list[LongitudinalCausalTimeline] = []
    for tl in timelines:
        day_cursor = 0.0
        new_recs: list[LongitudinalCausalRecord] = []
        for idx, rec in enumerate(tl.intervals):
            # Wide irregular clinic visit spacing (10d to 70d) -> triggers irregular_visit_flag
            dt = float(rng.uniform(10.0, 70.0))
            comp_ev = bool(idx == n_intervals - 1 and not rec.censored and rng.random() < 0.06)
            new_recs.append(
                rec.model_copy(
                    update={
                        "start_day": round(day_cursor, 2),
                        "end_day": round(day_cursor + dt, 2),
                        "competing_event": comp_ev,
                    }
                )
            )
            day_cursor += dt
        updated.append(tl.model_copy(update={"intervals": new_recs}))
    return updated, outcomes, exact_slope
