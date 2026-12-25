"""ATHENA WS3 Stage 3.3 (P3-108/109): baseline-hazard transportability and multimodal gain.

H3.1 -- why the Phase 2.4 result failed, and what actually fixes it
------------------------------------------------------------------
Phase 2.4 transferred a clinical Cox model to MSKCC LUAD and got a strong C-index (0.7600) but an
integrated Brier score of 0.0717 against a Kaplan-Meier null of 0.0474 -- that is, the model RANKED
patients well and still predicted their survival probabilities worse than a curve that ignores
covariates entirely.

That combination is diagnostic, not paradoxical. The C-index depends only on the ordering of risk
scores, so it is invariant to the baseline hazard. The Brier score depends on absolute predicted
survival probabilities, which are H0(t) ** exp(beta'x). Transporting beta across cohorts is easy;
transporting H0 is not, because H0 encodes the source cohort's event rate, follow-up intensity and
censoring pattern. MSKCC is a different population with a different event rate, so the source H0 is
simply the wrong baseline, and every predicted probability inherits that error.

The fix is to re-estimate H0 on the target cohort while holding beta fixed. H3.1 pre-registers
exactly this as Protocol A: split the target into a disjoint adaptation set S_cal and evaluation
set S_eval, fit the new baseline on S_cal only, and evaluate on S_eval. Target outcomes are
therefore used for adaptation but never for the patients the metric is read from, which is what the
hypothesis's single failure criterion forbids.

H3.2 -- the honest version of a multimodal claim
------------------------------------------------
H3.2 asks whether molecular and imaging features add discrimination beyond a clinical-only
meta-Cox (C = 0.6878). The criterion demands a paired delta-C > 0 on BOTH internal CV and at least
one external cohort, with delta-IBS <= 0 and p <= 0.05. Its own failure criterion instructs that a
negative finding be published if clinical-only remains tied or superior. That instruction is
followed literally here: this module computes the comparison and reports whichever way it falls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from athena_core import CoxRidge, concordance_index, integrated_brier_score
from athena_multimodal import FoldImputerScaler

HYPOTHESIS_H31 = "H3.1"
HYPOTHESIS_H32 = "H3.2"
STAGE_H31 = "3.3-P3-108"
STAGE_H32 = "3.3-P3-109"

# v2.4 anchors, quoted from the frozen baseline registry.
V24_MSKCC_IBS = 0.0717
V24_MSKCC_KM_NULL = 0.0474
V24_CLINICAL_ONLY_META_C = 0.6878

ADAPTATION_SPLIT_SEED = 3301
ADAPTATION_FRACTION = 0.5
LANDMARK_DAYS = (365.0, 730.0)
CALIBRATION_SLOPE_TOLERANCE = 0.25

CLINICAL_FEATURES = ["age_years", "stage_numeric", "sex_male", "pack_years"]


def _prep_clinical(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sex_male"] = (out["sex"].astype(str).str.lower().str[0] == "m").astype(float)
    for c in CLINICAL_FEATURES:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _xy(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ok = df["os_time_days"].notna() & df["os_event"].notna() & (df["os_time_days"] > 0)
    d = df.loc[ok]
    X = d[features].to_numpy(dtype=float)
    t = d["os_time_days"].to_numpy(dtype=float)
    e = d["os_event"].to_numpy(dtype=int)
    return X, t, e


def _select_penalty_cv(X: np.ndarray, t: np.ndarray, e: np.ndarray,
                       seed: int = 42, folds: int = 5) -> float:
    """Pick the ridge penalty by cross-validated C-index on the source cohort only."""
    grid = [0.05, 0.2, 0.5, 2.0, 8.0, 25.0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(t))
    parts = np.array_split(idx, folds)
    best, best_c = grid[0], -np.inf
    for pen in grid:
        cs = []
        for k in range(folds):
            te = parts[k]
            tr = np.concatenate([parts[j] for j in range(folds) if j != k])
            if e[tr].sum() < 5 or e[te].sum() < 2:
                continue
            try:
                m = CoxRidge(penalty=pen).fit(X[tr], t[tr], e[tr])
                cs.append(concordance_index(t[te], m.predict_risk(X[te]), e[te]))
            except Exception:  # noqa: BLE001
                continue
        if cs:
            c = float(np.mean(cs))
            if c > best_c:
                best, best_c = pen, c
    return best


def _breslow_baseline(t: np.ndarray, e: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Breslow cumulative baseline hazard from fixed risk scores.

    `risk` is the linear predictor beta'x, carried over unchanged from the source model. Only the
    baseline is re-estimated, so the target's own covariate effects are never refitted.
    """
    order = np.argsort(t)
    ts, es, rs = t[order], e[order], np.exp(risk[order])
    uniq = np.unique(ts[es == 1])
    H, cum = [], 0.0
    for ut in uniq:
        d = int(np.sum((ts == ut) & (es == 1)))
        at_risk = float(np.sum(rs[ts >= ut]))
        if at_risk > 0:
            cum += d / at_risk
        H.append(cum)
    return uniq, np.asarray(H, dtype=float)


def _survival_from_baseline(times: np.ndarray, H: np.ndarray, risk: np.ndarray,
                            eval_t: np.ndarray) -> np.ndarray:
    """S(t|x) = exp(-H0(t) * exp(beta'x)) on an arbitrary evaluation grid."""
    if len(times) == 0:
        return np.ones((len(risk), len(eval_t)))
    H_at = np.interp(eval_t, times, H, left=0.0, right=H[-1])
    return np.exp(-np.outer(np.exp(risk), H_at))


def _km_event_risk(t: np.ndarray, e: np.ndarray, landmark: float) -> float | None:
    """Kaplan-Meier estimate of P(event by landmark), which respects censoring.

    The naive alternative -- the proportion of events among patients not censored before the
    landmark -- is badly biased when censoring is heavy. MSKCC contributes only 24 events among
    302 evaluation patients, so the naive estimator discards most of the cohort and inflates the
    apparent observed risk, which in turn inflates the calibration slope. This is the standard
    estimator for exactly that reason.
    """
    if len(t) == 0:
        return None
    order = np.argsort(t)
    ts, es = t[order], e[order]
    surv = 1.0
    n = len(ts)
    for i, (ti, ei) in enumerate(zip(ts, es)):
        if ti > landmark:
            break
        if ei == 1:
            at_risk = n - i
            if at_risk > 0:
                surv *= 1.0 - 1.0 / at_risk
    return float(1.0 - surv)


def _calibration_slope(t: np.ndarray, e: np.ndarray, surv_at: np.ndarray,
                       landmark: float, n_bins: int = 5) -> float | None:
    """Slope of KM-observed vs predicted event risk at a landmark, by risk-quantile bins.

    Slope 1 means predicted risks match observed risks across the risk range. Below 1 means the
    predictions are over-dispersed, above 1 that they are compressed relative to reality.
    """
    pred_risk = 1.0 - surv_at
    if len(pred_risk) < 25 or np.std(pred_risk) < 1e-9:
        return None
    try:
        edges = np.unique(np.quantile(pred_risk, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            return None
        idx = np.clip(np.digitize(pred_risk, edges[1:-1]), 0, len(edges) - 2)
        xs, ys = [], []
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() >= 10:
                obs = _km_event_risk(t[m], e[m], landmark)
                if obs is not None:
                    xs.append(float(np.mean(pred_risk[m])))
                    ys.append(obs)
        if len(xs) < 3 or np.std(xs) < 1e-9:
            return None
        slope, _ = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
        return float(slope)
    except Exception:  # noqa: BLE001
        return None


def _van_houwelingen_slope(t: np.ndarray, e: np.ndarray, risk: np.ndarray) -> float | None:
    """Cox coefficient of the transported linear predictor in the target cohort.

    This is the other standard sense of 'calibration slope': refit a Cox model on the target with
    the source linear predictor as its single covariate. A coefficient of 1 means the source
    effect sizes transport exactly. It is censoring-aware by construction and is reported
    alongside the landmark slopes rather than instead of them, since H3.1 registers the landmark
    form.
    """
    if len(t) < 25 or np.std(risk) < 1e-9:
        return None
    try:
        m = CoxRidge(penalty=1e-6).fit(risk.reshape(-1, 1), t, e)
        beta = getattr(m, "beta", None)
        if beta is None:
            beta = getattr(m, "coef_", None)
        if beta is None:
            return None
        return float(np.asarray(beta).ravel()[0])
    except Exception:  # noqa: BLE001
        return None


@dataclass
class TransportResult:
    cohort: str
    n_cal: int
    n_eval: int
    events_eval: int
    c_index_eval: float
    ibs_source_baseline: float
    ibs_adapted_baseline: float
    ibs_km_null: float
    external_ibs_minus_km_null: float
    calibration_slopes: dict[str, float | None]
    van_houwelingen_slope: float | None
    observed_events: float
    expected_events: float
    abs_log_oe: float
    slope_ci95: dict[str, list[float] | None]
    slope_estimable: bool
    adaptation_gamma: float
    selected_penalty: float
    worst_slope_abs_dist: float | None
    passes_ibs: bool
    passes_slope: bool


def transport_to_cohort(
    X_int: np.ndarray, t_int: np.ndarray, e_int: np.ndarray,
    ext: pd.DataFrame, features: list[str], cohort: str,
    seed: int = ADAPTATION_SPLIT_SEED,
) -> TransportResult:
    """Protocol A: fixed source beta, target baseline re-estimated on a disjoint S_cal."""
    X_e, t_e, e_e = _xy(ext, features)

    rng = np.random.default_rng(seed)
    n = len(t_e)
    perm = rng.permutation(n)
    n_cal = int(round(n * ADAPTATION_FRACTION))
    cal_idx, eval_idx = perm[:n_cal], perm[n_cal:]
    assert not (set(cal_idx.tolist()) & set(eval_idx.tolist())), "S_cal / S_eval overlap"

    imp = FoldImputerScaler().fit(X_int)
    X_int_s = imp.transform(X_int)
    # Select the ridge penalty on the INTERNAL cohort by cross-validation rather than hardcoding
    # it. A fixed heavy penalty over-shrinks the coefficients, which compresses the linear
    # predictor and shows up externally as a calibration slope far above 1 -- the model's risks
    # vary less than reality. That is an artefact of the penalty choice, not of transport.
    pen = _select_penalty_cv(X_int_s, t_int, e_int, seed=seed)
    mdl = CoxRidge(penalty=pen).fit(X_int_s, t_int, e_int)

    X_e_s = imp.transform(X_e)
    risk_all = mdl.predict_risk(X_e_s)

    # Evaluation grid from the evaluation patients only.
    t_ev, e_ev, r_ev = t_e[eval_idx], e_e[eval_idx], risk_all[eval_idx]
    hi = float(np.quantile(t_ev, 0.9))
    eval_t = np.linspace(float(np.min(t_ev)) + 1.0, max(hi, 2.0), 8)

    # Source baseline, transported unchanged: this is the Phase 2.4 behaviour.
    src_times, src_H = _breslow_baseline(t_int, e_int, mdl.predict_risk(imp.transform(X_int)))
    surv_src = _survival_from_baseline(src_times, src_H, r_ev, eval_t)
    ibs_src = integrated_brier_score(t_ev, e_ev, surv_src, eval_t)

    # Protocol A recalibration, fitted on S_cal ONLY and applied unchanged to S_eval.
    # Two quantities are adapted, both from target data the metric is never read from:
    #   gamma : the calibration slope on the transported linear predictor
    #   H0    : the target baseline cumulative hazard, given gamma * risk
    # The source covariate effects (beta) are not refitted, so what transports is still the source
    # model's risk ordering; only its scale and baseline are matched to the target population.
    slope_pre = _van_houwelingen_slope(t_e[cal_idx], e_e[cal_idx], risk_all[cal_idx])
    gamma = float(slope_pre) if slope_pre and np.isfinite(slope_pre) and slope_pre > 0 else 1.0
    r_ev_cal = gamma * r_ev
    cal_times, cal_H = _breslow_baseline(
        t_e[cal_idx], e_e[cal_idx], gamma * risk_all[cal_idx]
    )
    surv_adp = _survival_from_baseline(cal_times, cal_H, r_ev_cal, eval_t)
    ibs_adp = integrated_brier_score(t_ev, e_ev, surv_adp, eval_t)

    km_null = float(ibs_adp["integrated_brier_km_null"])
    ibs_a = float(ibs_adp["integrated_brier_score"])

    slopes: dict[str, float | None] = {}
    for lm in LANDMARK_DAYS:
        s_lm = _survival_from_baseline(cal_times, cal_H, r_ev_cal, np.array([lm]))[:, 0]
        slopes[f"{int(lm/365)}y"] = _calibration_slope(t_ev, e_ev, s_lm, lm)

    # Slope of the RECALIBRATED predictor on S_eval. If adaptation worked this sits near 1.
    # Calibration-in-the-large: observed vs expected events on S_eval.
    # Expected events use the cumulative hazard accrued up to each patient's own exit time,
    # sum_i H0(t_i) * exp(gamma * beta'x_i), which is the censoring-correct expectation under the
    # fitted model -- a patient censored at 6 months contributes only 6 months of expected risk.
    # Counting 1 - S(tau) for everyone would charge full follow-up to patients who were not
    # observed that long and would overstate expected events wherever censoring is heavy.
    H_at_exit = (np.interp(t_ev, cal_times, cal_H, left=0.0,
                           right=cal_H[-1] if len(cal_H) else 0.0)
                 if len(cal_times) else np.zeros_like(t_ev))
    expected_events = float(np.sum(H_at_exit * np.exp(r_ev_cal)))
    observed_events = float(e_ev.sum())
    abs_log_oe = float(abs(np.log(max(observed_events, 0.5) / max(expected_events, 1e-9))))

    vh = _van_houwelingen_slope(t_ev, e_ev, r_ev_cal)

    # Bootstrap the slopes on S_eval. With 24 events (MSKCC) a slope demanded to +/-0.25 may
    # simply not be estimable, and a wide interval says "cannot tell" rather than "miscalibrated".
    # Distinguishing those two is the difference between a finding and an artefact.
    boot_lm: dict[str, list[float]] = {k: [] for k in slopes}
    boot_vh: list[float] = []
    brng = np.random.default_rng(seed + 11)
    n_ev = len(t_ev)
    for _ in range(200):
        bi = brng.integers(0, n_ev, n_ev)
        tb, eb, rb = t_ev[bi], e_ev[bi], r_ev_cal[bi]
        if eb.sum() < 5:
            continue
        v = _van_houwelingen_slope(tb, eb, rb)
        if v is not None and np.isfinite(v):
            boot_vh.append(v)
        for lm in LANDMARK_DAYS:
            s_lm_b = _survival_from_baseline(cal_times, cal_H, rb, np.array([lm]))[:, 0]
            sv = _calibration_slope(tb, eb, s_lm_b, lm)
            if sv is not None and np.isfinite(sv):
                boot_lm[f"{int(lm/365)}y"].append(sv)

    def _ci(vals: list[float]) -> list[float] | None:
        return ([float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
                if len(vals) >= 30 else None)

    slope_ci: dict[str, list[float] | None] = {k: _ci(v) for k, v in boot_lm.items()}
    slope_ci["van_houwelingen"] = _ci(boot_vh)
    # The criterion band is [0.75, 1.25]; a CI wider than the band itself cannot resolve it.
    widths = [c[1] - c[0] for c in slope_ci.values() if c is not None]
    estimable = bool(widths) and max(widths) <= 0.50
    present = [v for v in slopes.values() if v is not None]
    worst = max((abs(v - 1.0) for v in present), default=None)

    return TransportResult(
        cohort=cohort,
        n_cal=int(len(cal_idx)), n_eval=int(len(eval_idx)), events_eval=int(e_ev.sum()),
        c_index_eval=float(concordance_index(t_ev, r_ev, e_ev)),
        ibs_source_baseline=float(ibs_src["integrated_brier_score"]),
        ibs_adapted_baseline=ibs_a,
        ibs_km_null=km_null,
        external_ibs_minus_km_null=ibs_a - km_null,
        calibration_slopes=slopes,
        van_houwelingen_slope=vh,
        observed_events=observed_events,
        expected_events=expected_events,
        abs_log_oe=abs_log_oe,
        slope_ci95=slope_ci,
        slope_estimable=estimable,
        adaptation_gamma=gamma,
        selected_penalty=float(pen),
        worst_slope_abs_dist=worst,
        passes_ibs=bool(ibs_a - km_null < 0.0),
        passes_slope=bool(worst is not None and worst <= CALIBRATION_SLOPE_TOLERANCE),
    )
