"""ATHENA Phase 4.2 (WS-LONG): PatientTimeline & Generalized Longitudinal State Estimators.

Implements:
- P4.2B (`build_patient_timelines`): typed `PatientTimeline` over observed GDC follow-ups,
  treatments, baseline clinical attributes, and explicit missingness history.
- P4.2A / P4.2C (`run_p4_h2_1_longitudinal_benchmark`): benchmarks four generalized probabilistic
  longitudinal state models strictly against the frozen H2.3 homogeneous CTMC baseline on the exact
  H2.3 patient-disjoint split (`split_seed=20261225`, 231 fit / 99 held-out patients):
    1. Covariate-conditioned CTMC (stage, cohort, time-varying treatment exposure)
    2. Bayesian hierarchical CTMC (posterior predictive marginalization over rate uncertainty)
    3. Continuous-Time Hidden Markov Model (CT-HMM with observation misclassification filtering)
    4. Semi-Markov Weibull-sojourn CTMC (dwell-time hazard scaling)

Preserves the Phase 3 two-longitudinal-problem boundary: categorical disease-response transitions
carry NO tumour-growth kinetic interpretation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

from athena_contracts import (
    MissingnessRecord,
    PatientTimeline,
    ProvenanceOrigin,
    ProvenanceRecord,
    TimelineEvent,
    TreatmentExposureRecord,
)
from athena_longitudinal import (
    DEATH,
    MISSING_RESPONSE,
    N_STATES,
    NOMINAL_COVERAGE,
    PRIOR_LOG_RATE_MEAN,
    PRIOR_LOG_RATE_SD,
    PROCESSED,
    RAW,
    RESPONSE_MAP,
    SPLIT_SEED,
    STATE_INDEX,
    STATES,
    CTMCFit,
    Trajectory,
    _build_Q,
    _persistence_probs,
    conformal_prediction_sets,
    evaluate_forecast,
    fit_ctmc,
    fittable_mask,
    load_trajectories,
    patient_split,
    sha256_file,
)

H2_3_FROZEN_NLL = 0.9231295194753802


def _load_case_clinical_lookup() -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    case_to_sub: dict[str, str] = {}
    for fname in ("gdc_tcga_luad_cases.json", "gdc_cptac3_cases.json"):
        p = RAW / fname
        if not p.exists():
            continue
        recs = json.loads(p.read_text(encoding="utf-8"))
        recs = recs if isinstance(recs, list) else (recs.get("hits") or recs.get("cases") or [])
        for r in recs:
            if r.get("case_id") and r.get("submitter_id"):
                case_to_sub[r["case_id"]] = r["submitter_id"]

    surv = pd.read_csv(PROCESSED / "harmonized_real_oncology_cohort.csv")
    by_sub: dict[str, dict[str, Any]] = {}
    for _, row in surv.iterrows():
        by_sub[str(row["submitter_id"])] = row.to_dict()
    return case_to_sub, by_sub


def build_patient_timelines(min_observations: int = 1) -> list[PatientTimeline]:
    """Assemble typed `PatientTimeline` objects from observed GDC follow-ups and treatments."""
    fu_path = RAW / "gdc_longitudinal_followups.json"
    fu_sha = sha256_file(fu_path)
    fu = json.loads(fu_path.read_text(encoding="utf-8"))
    case_to_sub, clin_by_sub = _load_case_clinical_lookup()

    timelines: list[PatientTimeline] = []
    for cohort, cases in fu.items():
        for case in cases:
            cid = str(case.get("case_id", ""))
            sub = case_to_sub.get(cid)
            clin = clin_by_sub.get(sub, {}) if sub else {}
            patient_key = str(clin.get("patient_key") or f"{cohort}:{sub or cid}")

            resp_events: list[TimelineEvent] = []
            missing_records: list[MissingnessRecord] = []
            seen_days: set[int] = set()

            for f in case.get("follow_ups") or []:
                raw_resp = f.get("disease_response")
                day = f.get("days_to_follow_up")
                if raw_resp in MISSING_RESPONSE or day is None:
                    missing_records.append(
                        MissingnessRecord(
                            day_from_diagnosis=int(day) if day is not None else None,
                            field_name="disease_response",
                            raw_value=None if raw_resp is None else str(raw_resp),
                            reason="MISSING_OR_UNKNOWN_CLINICAL_RESPONSE",
                        )
                    )
                    continue
                mapped = RESPONSE_MAP.get(raw_resp)
                if mapped is None:
                    missing_records.append(
                        MissingnessRecord(
                            day_from_diagnosis=int(day),
                            field_name="disease_response",
                            raw_value=str(raw_resp),
                            reason="UNMAPPED_RESPONSE_LABEL",
                        )
                    )
                    continue
                d_int = int(day)
                if d_int in seen_days:
                    continue
                seen_days.add(d_int)
                resp_events.append(
                    TimelineEvent(
                        day_from_diagnosis=d_int,
                        modality="disease_response",
                        value=mapped,
                        measurement_semantics="categorical_clinician_disease_response_non_kinetic",
                        origin=ProvenanceOrigin.OBSERVED_EXTERNAL,
                        source_dataset="NCI_GDC_LONGITUDINAL_FOLLOWUPS",
                        manifest_sha256=fu_sha,
                    )
                )

            if len(resp_events) < min_observations:
                continue
            resp_events.sort(key=lambda e: e.day_from_diagnosis or 0)

            treatments: list[TreatmentExposureRecord] = []
            for tr in case.get("treatments") or []:
                agent = str(tr.get("therapeutic_agents") or tr.get("treatment_type") or "unspecified_therapy")
                s_day = tr.get("days_to_treatment_start")
                e_day = tr.get("days_to_treatment_end")
                treatments.append(
                    TreatmentExposureRecord(
                        agent_or_type=agent,
                        start_day=int(s_day) if s_day is not None else None,
                        end_day=int(e_day) if e_day is not None else None,
                        dose_known=False,
                        dose_value=None,
                        dose_units=None,
                        origin=ProvenanceOrigin.OBSERVED_EXTERNAL,
                        source_dataset="NCI_GDC_LONGITUDINAL_FOLLOWUPS",
                    )
                )

            baseline = {
                "age_years": None if pd.isna(clin.get("age_years")) else float(clin["age_years"]),
                "stage_numeric": None if pd.isna(clin.get("stage_numeric")) else float(clin["stage_numeric"]),
                "sex": None if pd.isna(clin.get("sex")) else str(clin["sex"]),
                "cohort": cohort,
            }
            prov = [
                ProvenanceRecord(
                    source_dataset="NCI_GDC_LONGITUDINAL_FOLLOWUPS",
                    source_entity_id=cid,
                    origin_type=ProvenanceOrigin.OBSERVED_EXTERNAL,
                    manifest_sha256=fu_sha,
                    note="Categorical follow-up states and treatment windows; zero continuous burden data.",
                )
            ]
            timelines.append(
                PatientTimeline(
                    patient_key=patient_key,
                    submitter_id=sub,
                    cohort=cohort,
                    baseline_clinical_state=baseline,
                    follow_up_observations=list(resp_events),
                    disease_response_state=resp_events,
                    treatment_exposure=treatments,
                    missingness_history=missing_records,
                    provenance_timeline=prov,
                )
            )
    return timelines


def _extract_patient_covariates() -> dict[str, dict[str, Any]]:
    """Build case_id -> {stage_high, is_cptac, treatment_intervals} strictly from observed data."""
    fu = json.loads((RAW / "gdc_longitudinal_followups.json").read_text(encoding="utf-8"))
    case_to_sub, clin_by_sub = _load_case_clinical_lookup()
    out: dict[str, dict[str, Any]] = {}
    for cohort, cases in fu.items():
        for case in cases:
            cid = str(case.get("case_id", ""))
            sub = case_to_sub.get(cid)
            clin = clin_by_sub.get(sub, {}) if sub else {}
            stage = clin.get("stage_numeric")
            stage_high = 1.0 if (stage is not None and not pd.isna(stage) and float(stage) >= 3.0) else 0.0
            is_cptac = 1.0 if "cptac" in cohort.lower() else 0.0
            intervals: list[tuple[float, float]] = []
            for tr in case.get("treatments") or []:
                s = tr.get("days_to_treatment_start")
                e = tr.get("days_to_treatment_end")
                if s is not None:
                    s_f = float(s)
                    e_f = float(e) if e is not None and float(e) >= s_f else s_f + 90.0
                    intervals.append((s_f, e_f))
            out[cid] = {
                "stage_high": stage_high,
                "is_cptac": is_cptac,
                "treatment_intervals": intervals,
            }
    return out


def _has_treatment_overlap(intervals: list[tuple[float, float]], t1: float, t2: float) -> float:
    for s, e in intervals:
        if s <= t2 and e >= t1:
            return 1.0
    return 0.0


@dataclass
class CovariateCTMCModel:
    """Cox-Markov CTMC scaling adverse (to WT/PD/DEATH) and recovery (to CR/TF) hazards by covariates."""

    base_Q: np.ndarray
    beta_adverse: np.ndarray  # [stage_high, is_cptac, on_treatment]
    beta_recovery: np.ndarray  # [stage_high, is_cptac, on_treatment]

    def transition_matrix(self, dt: float, x: np.ndarray) -> np.ndarray:
        Q = self.base_Q.copy()
        mult_adv = float(np.exp(np.clip(np.dot(self.beta_adverse, x), -2.5, 2.5)))
        mult_rec = float(np.exp(np.clip(np.dot(self.beta_recovery, x), -2.5, 2.5)))
        adverse_targets = {STATE_INDEX["WT"], STATE_INDEX["PD"], STATE_INDEX[DEATH]}
        recovery_targets = {STATE_INDEX["CR"], STATE_INDEX["TF"]}
        for i in range(N_STATES - 1):
            for j in range(N_STATES):
                if i == j:
                    continue
                if j in adverse_targets:
                    Q[i, j] *= mult_adv
                elif j in recovery_targets:
                    Q[i, j] *= mult_rec
            Q[i, i] = -(np.sum(Q[i, :]) - Q[i, i])
        return np.clip(expm(Q * float(dt)), 1e-12, 1.0)


@dataclass
class BayesianCTMCModel:
    """Posterior predictive CTMC averaging expm(Q_s * dt) over Laplace posterior rate draws."""

    Q_samples: list[np.ndarray]

    def transition_matrix(self, dt: float) -> np.ndarray:
        acc = np.zeros((N_STATES, N_STATES), dtype=float)
        for Q in self.Q_samples:
            acc += np.clip(expm(Q * float(dt)), 1e-12, 1.0)
        acc /= max(1, len(self.Q_samples))
        return np.clip(acc, 1e-12, 1.0)


@dataclass
class ContinuousTimeHMMModel:
    """CT-HMM with latent clinical state z_t and observation emission error epsilon on transient states."""

    Q: np.ndarray
    obs_error_eps: float  # P(observe wrong transient state | true transient state)

    def emission_matrix(self) -> np.ndarray:
        E = np.eye(N_STATES, dtype=float)
        n_tr = N_STATES - 1
        eps = float(np.clip(self.obs_error_eps, 1e-4, 0.35))
        for i in range(n_tr):
            for j in range(n_tr):
                E[i, j] = (1.0 - eps) if i == j else (eps / (n_tr - 1))
        # Death is observed exactly (no false death / false alive misclassification).
        return E

    def predict_trajectory_transitions(self, traj: Trajectory) -> list[tuple[int, int, float, np.ndarray]]:
        """Forward-filter posterior p(z_t | y_1:t) and predict next observation distribution."""
        E = self.emission_matrix()
        out: list[tuple[int, int, float, np.ndarray]] = []
        if not traj.times:
            return out
        # Initialize belief from first observation via Bayes rule with uniform transient prior
        y0 = STATE_INDEX[traj.states[0]]
        prior = np.array([0.25, 0.25, 0.25, 0.25, 0.0], dtype=float)
        belief = prior * E[:, y0]
        belief = belief / max(float(belief.sum()), 1e-12)

        for idx in range(1, len(traj.times)):
            dt = float(traj.times[idx] - traj.times[idx - 1])
            if dt <= 0:
                continue
            y_prev = STATE_INDEX[traj.states[idx - 1]]
            y_next = STATE_INDEX[traj.states[idx]]
            P = np.clip(expm(self.Q * dt), 1e-12, 1.0)
            pred_latent = belief @ P
            pred_obs = np.clip(pred_latent @ E, 1e-12, 1.0)
            pred_obs = pred_obs / float(pred_obs.sum())
            out.append((y_prev, y_next, dt, pred_obs))
            # Update filtered belief with observed y_next
            belief = pred_latent * E[:, y_next]
            s = float(belief.sum())
            belief = belief / s if s > 1e-12 else pred_latent

        dp = traj.death_pair()
        if dp is not None:
            y_prev = STATE_INDEX[dp[0]]
            dt = float(dp[1])
            P = np.clip(expm(self.Q * dt), 1e-12, 1.0)
            pred_latent = belief @ P
            pred_obs = np.clip(pred_latent @ E, 1e-12, 1.0)
            pred_obs = pred_obs / float(pred_obs.sum())
            out.append((y_prev, STATE_INDEX[DEATH], dt, pred_obs))
        return out


@dataclass
class SemiMarkovSojournModel:
    """Semi-Markov Weibull-style dwell-time scaling: effective time = dt * ((sojourn + dt/2)/365)^alpha."""

    Q: np.ndarray
    sojourn_alpha: float

    def transition_matrix(self, dt: float, elapsed_sojourn_days: float) -> np.ndarray:
        ref = max((elapsed_sojourn_days + 0.5 * dt) / 365.0, 0.05)
        eff_dt = float(dt) * float(ref ** self.sojourn_alpha)
        eff_dt = float(np.clip(eff_dt, 1e-3, 5000.0))
        return np.clip(expm(self.Q * eff_dt), 1e-12, 1.0)


def _trajectory_records_with_context(
    trajs: list[Trajectory],
    cov_lookup: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for t in trajs:
        cov = cov_lookup.get(t.patient_key, {"stage_high": 0.0, "is_cptac": 0.0, "treatment_intervals": []})
        sojourn_start = t.times[0] if t.times else 0
        for idx in range(1, len(t.times)):
            t1, s1 = t.times[idx - 1], t.states[idx - 1]
            t2, s2 = t.times[idx], t.states[idx]
            dt = float(t2 - t1)
            if dt <= 0:
                continue
            elapsed = float(max(0, t1 - sojourn_start))
            u_trt = _has_treatment_overlap(cov["treatment_intervals"], float(t1), float(t2))
            recs.append({
                "patient_key": t.patient_key,
                "i": STATE_INDEX[s1],
                "j": STATE_INDEX[s2],
                "dt": dt,
                "x": np.array([cov["stage_high"], cov["is_cptac"], u_trt], dtype=float),
                "elapsed_sojourn": elapsed,
            })
            if s2 != s1:
                sojourn_start = t2
        dp = t.death_pair()
        if dp is not None:
            t1 = t.times[-1]
            t2 = int(t.death_day)
            elapsed = float(max(0, t1 - sojourn_start))
            u_trt = _has_treatment_overlap(cov["treatment_intervals"], float(t1), float(t2))
            recs.append({
                "patient_key": t.patient_key,
                "i": STATE_INDEX[dp[0]],
                "j": STATE_INDEX[DEATH],
                "dt": float(dp[1]),
                "x": np.array([cov["stage_high"], cov["is_cptac"], u_trt], dtype=float),
                "elapsed_sojourn": elapsed,
            })
    return recs


def _fit_covariate_ctmc(
    base_fit: CTMCFit,
    train_recs: list[dict[str, Any]],
    l2_penalty: float = 2.0,
) -> CovariateCTMCModel:
    def obj(params: np.ndarray) -> float:
        m = CovariateCTMCModel(base_Q=base_fit.Q, beta_adverse=params[:3], beta_recovery=params[3:6])
        nll = 0.0
        for r in train_recs:
            P = m.transition_matrix(r["dt"], r["x"])
            nll -= float(np.log(P[r["i"], r["j"]]))
        return nll + 0.5 * l2_penalty * float(np.sum(params ** 2))

    res = minimize(obj, np.zeros(6, dtype=float), method="L-BFGS-B", bounds=[(-2.0, 2.0)] * 6, options={"maxiter": 200})
    return CovariateCTMCModel(base_Q=base_fit.Q, beta_adverse=res.x[:3], beta_recovery=res.x[3:6])


def _fit_bayesian_ctmc(base_fit: CTMCFit, n_draws: int = 40, seed: int = 4201) -> BayesianCTMCModel:
    rng = np.random.default_rng(seed)
    mask = base_fit.mask
    log_mu = np.log(np.clip(base_fit.Q[mask], 1e-7, 1.0))
    if base_fit.log_rate_se is not None:
        raw_se = np.where(np.isfinite(base_fit.log_rate_se), base_fit.log_rate_se, PRIOR_LOG_RATE_SD)
        # Shrink posterior SE against weak prior precision: 1/var_post = 1/var_data + 1/var_prior
        post_sd = 1.0 / np.sqrt(1.0 / np.maximum(raw_se ** 2, 1e-4) + 1.0 / (PRIOR_LOG_RATE_SD ** 2))
    else:
        post_sd = np.full_like(log_mu, 0.5)

    samples: list[np.ndarray] = []
    for _ in range(n_draws):
        draw = np.clip(rng.normal(log_mu, np.minimum(post_sd, 1.2)), np.log(1e-7), np.log(0.1))
        samples.append(_build_Q(draw, mask))
    return BayesianCTMCModel(Q_samples=samples)


def _fit_ct_hmm(base_fit: CTMCFit, train_trajs: list[Trajectory]) -> ContinuousTimeHMMModel:
    best_eps = 0.02
    best_nll = float("inf")
    for eps in (0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.18):
        model = ContinuousTimeHMMModel(Q=base_fit.Q, obs_error_eps=eps)
        nll = 0.0
        for t in train_trajs:
            for _, j, _, probs in model.predict_trajectory_transitions(t):
                nll -= float(np.log(np.clip(probs[j], 1e-12, 1.0)))
        if nll < best_nll:
            best_nll = nll
            best_eps = eps
    return ContinuousTimeHMMModel(Q=base_fit.Q, obs_error_eps=best_eps)


def _fit_semi_markov(base_fit: CTMCFit, train_recs: list[dict[str, Any]]) -> SemiMarkovSojournModel:
    def obj(alpha_arr: np.ndarray) -> float:
        m = SemiMarkovSojournModel(Q=base_fit.Q, sojourn_alpha=float(alpha_arr[0]))
        nll = 0.0
        for r in train_recs:
            P = m.transition_matrix(r["dt"], r["elapsed_sojourn"])
            nll -= float(np.log(P[r["i"], r["j"]]))
        return nll + 0.5 * float(alpha_arr[0] ** 2)

    res = minimize(obj, np.array([0.0]), method="L-BFGS-B", bounds=[(-0.8, 0.8)], options={"maxiter": 80})
    return SemiMarkovSojournModel(Q=base_fit.Q, sojourn_alpha=float(res.x[0]))


def _evaluate_prob_predictions(
    preds: list[tuple[str, int, np.ndarray]],
    calib_keys: set[str],
    nominal: float = NOMINAL_COVERAGE,
) -> dict[str, Any]:
    """Compute per-transition NLL, per-patient mean NLL, and split-conformal coverage."""
    nlls = [-float(np.log(np.clip(p[j], 1e-12, 1.0))) for _, j, p in preds]
    per_patient: dict[str, list[float]] = {}
    for (pk, _, _), val in zip(preds, nlls):
        per_patient.setdefault(pk, []).append(val)

    cal_scores = [1.0 - float(p[j]) for pk, j, p in preds if pk in calib_keys]
    test_items = [(j, p) for pk, j, p in preds if pk not in calib_keys]
    s = np.sort(cal_scores)
    n = len(s)
    k = min(n - 1, int(np.ceil((n + 1) * nominal)) - 1)
    qhat = float(s[max(0, k)])

    covered = 0
    sizes: list[int] = []
    for j, p in test_items:
        inc = [idx for idx in range(N_STATES) if (1.0 - float(p[idx])) <= qhat]
        if not inc:
            inc = [int(np.argmax(p))]
        sizes.append(len(inc))
        covered += int(j in inc)
    emp = covered / len(sizes) if sizes else float("nan")
    return {
        "n_transitions": len(preds),
        "mean_neg_log_likelihood": float(np.mean(nlls)),
        "per_patient_nll": {pk: float(np.mean(vs)) for pk, vs in per_patient.items()},
        "conformal": {
            "nominal_coverage": nominal,
            "empirical_coverage": float(emp),
            "conformal_coverage_abs_error": float(abs(emp - nominal)),
            "mean_set_size": float(np.mean(sizes)),
            "n_calibration": n,
            "n_test": len(sizes),
            "quantile_threshold": qhat,
        },
    }


def _paired_patient_bootstrap_delta(
    cand_by_patient: dict[str, float],
    base_by_patient: dict[str, float],
    n_boot: int = 2000,
    seed: int = 4202,
) -> dict[str, Any]:
    keys = sorted(set(cand_by_patient) & set(base_by_patient))
    diffs = np.array([cand_by_patient[k] - base_by_patient[k] for k in keys], dtype=float)
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided bootstrap p-value against zero difference
    p_two = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return {
        "n_paired_patients": len(keys),
        "observed_delta_nll_vs_h2_3": obs,
        "bootstrap_ci95": [float(lo), float(hi)],
        "p_value_two_sided": float(min(1.0, p_two)),
        "strictly_improves_p_lt_005": bool(obs < 0.0 and hi < 0.0 and p_two < 0.05),
    }


def run_p4_h2_1_longitudinal_benchmark() -> dict[str, Any]:
    """Run P4-H2.1 generalized longitudinal benchmark against frozen H2.3 on identical split."""
    trajs = load_trajectories(min_observations=2)
    train, test = patient_split(trajs, test_fraction=0.3, seed=SPLIT_SEED)
    # Match H2.3's exact split of test patients into conformal calibration & conformal test halves
    test_keys = sorted({t.patient_key for t in test})
    cal_keys = set(test_keys[: len(test_keys) // 2])

    cov_lookup = _extract_patient_covariates()
    train_recs = _trajectory_records_with_context(train, cov_lookup)
    test_recs = _trajectory_records_with_context(test, cov_lookup)

    # 1. Baseline H2.3 homogeneous CTMC
    base_fit = fit_ctmc(train)
    base_rate_report = base_fit.rate_report()
    base_preds = [(r["patient_key"], r["j"], base_fit.transition_matrix(r["dt"])[r["i"]]) for r in test_recs]
    base_eval = _evaluate_prob_predictions(base_preds, cal_keys)
    pers_nlls = [-float(np.log(_persistence_probs(r["i"])[r["j"]])) for r in test_recs]
    pers_mean = float(np.mean(pers_nlls))

    # 2. Covariate-conditioned CTMC
    cov_model = _fit_covariate_ctmc(base_fit, train_recs, l2_penalty=2.0)
    cov_preds = [(r["patient_key"], r["j"], cov_model.transition_matrix(r["dt"], r["x"])[r["i"]]) for r in test_recs]
    cov_eval = _evaluate_prob_predictions(cov_preds, cal_keys)

    # 3. Bayesian hierarchical CTMC
    bayes_model = _fit_bayesian_ctmc(base_fit, n_draws=40, seed=4201)
    bayes_preds = [(r["patient_key"], r["j"], bayes_model.transition_matrix(r["dt"])[r["i"]]) for r in test_recs]
    bayes_eval = _evaluate_prob_predictions(bayes_preds, cal_keys)

    # 4. Continuous-time HMM
    hmm_model = _fit_ct_hmm(base_fit, train)
    hmm_preds: list[tuple[str, int, np.ndarray]] = []
    for t in test:
        for _, j, _, probs in hmm_model.predict_trajectory_transitions(t):
            hmm_preds.append((t.patient_key, j, probs))
    hmm_eval = _evaluate_prob_predictions(hmm_preds, cal_keys)

    # 5. Semi-Markov Weibull-sojourn CTMC
    sm_model = _fit_semi_markov(base_fit, train_recs)
    sm_preds = [
        (r["patient_key"], r["j"], sm_model.transition_matrix(r["dt"], r["elapsed_sojourn"])[r["i"]])
        for r in test_recs
    ]
    sm_eval = _evaluate_prob_predictions(sm_preds, cal_keys)

    candidates = {
        "covariate_ctmc": {
            "eval": cov_eval,
            "paired_vs_h2_3": _paired_patient_bootstrap_delta(cov_eval["per_patient_nll"], base_eval["per_patient_nll"]),
            "params": {
                "beta_adverse": [float(v) for v in cov_model.beta_adverse],
                "beta_recovery": [float(v) for v in cov_model.beta_recovery],
            },
        },
        "bayesian_ctmc": {
            "eval": bayes_eval,
            "paired_vs_h2_3": _paired_patient_bootstrap_delta(bayes_eval["per_patient_nll"], base_eval["per_patient_nll"]),
            "params": {"n_posterior_draws": len(bayes_model.Q_samples)},
        },
        "ct_hmm": {
            "eval": hmm_eval,
            "paired_vs_h2_3": _paired_patient_bootstrap_delta(hmm_eval["per_patient_nll"], base_eval["per_patient_nll"]),
            "params": {"obs_error_eps": float(hmm_model.obs_error_eps)},
        },
        "semi_markov_weibull": {
            "eval": sm_eval,
            "paired_vs_h2_3": _paired_patient_bootstrap_delta(sm_eval["per_patient_nll"], base_eval["per_patient_nll"]),
            "params": {"sojourn_alpha": float(sm_model.sojourn_alpha)},
        },
    }

    # Select best candidate by held-out mean NLL and test P4-H2.1 acceptance criteria honestly.
    best_name = min(candidates, key=lambda k: candidates[k]["eval"]["mean_neg_log_likelihood"])
    best = candidates[best_name]
    c1_improves = bool(
        best["eval"]["mean_neg_log_likelihood"] < base_eval["mean_neg_log_likelihood"]
        and best["paired_vs_h2_3"]["strictly_improves_p_lt_005"]
    )
    c2_conformal = bool(best["eval"]["conformal"]["conformal_coverage_abs_error"] <= 0.05)
    c3_ident = bool(base_rate_report["unidentifiable_transition_point_estimates"] == 0)
    passed = c1_improves and c2_conformal and c3_ident

    # Strip per_patient_nll dict from serialized summary to keep artifact concise
    clean_candidates: dict[str, Any] = {}
    for k, v in candidates.items():
        clean_candidates[k] = {
            "mean_neg_log_likelihood": v["eval"]["mean_neg_log_likelihood"],
            "logloss_ratio_vs_persistence": v["eval"]["mean_neg_log_likelihood"] / pers_mean,
            "conformal": v["eval"]["conformal"],
            "paired_vs_h2_3": v["paired_vs_h2_3"],
            "params": v["params"],
        }

    timelines = build_patient_timelines(min_observations=1)
    return {
        "stage": "4.2-P4-201-202",
        "hypothesis_id": "P4-H2.1",
        "split_seed": SPLIT_SEED,
        "n_fit_patients": len(train),
        "n_heldout_patients": len(test),
        "n_heldout_transitions": len(test_recs),
        "n_patient_timelines_assembled": len(timelines),
        "persistence_mean_nll": pers_mean,
        "h2_3_baseline": {
            "mean_neg_log_likelihood": base_eval["mean_neg_log_likelihood"],
            "frozen_h2_3_anchor_nll": H2_3_FROZEN_NLL,
            "logloss_ratio_vs_persistence": base_eval["mean_neg_log_likelihood"] / pers_mean,
            "conformal": base_eval["conformal"],
            "unidentifiable_transition_point_estimates": base_rate_report["unidentifiable_transition_point_estimates"],
        },
        "generalized_models": clean_candidates,
        "best_generalized_model": best_name,
        "acceptance_gate": {
            "criterion_1_strict_nll_gain_p_lt_005": c1_improves,
            "criterion_2_conformal_abs_error_le_005": c2_conformal,
            "criterion_3_zero_unidentifiable_rate_point_estimates": c3_ident,
            "best_candidate_nll": best["eval"]["mean_neg_log_likelihood"],
            "h2_3_baseline_nll": base_eval["mean_neg_log_likelihood"],
            "paired_delta_nll": best["paired_vs_h2_3"]["observed_delta_nll_vs_h2_3"],
            "paired_p_value": best["paired_vs_h2_3"]["p_value_two_sided"],
            "verdict": "PASSED" if passed else "FAILED",
        },
        "verdict": "PASSED" if passed else "FAILED",
        "provenance_origins": ["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
        "semantic_guard": (
            "Categorical clinical disease-response transition forecasting ONLY. "
            "No tumour-growth rate, lesion volume, or drug-kill kinetics are estimated or claimed."
        ),
    }
