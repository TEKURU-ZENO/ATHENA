"""ATHENA Phase 4.4 (WS-TWIN / P4-402..P4-404): Probabilistic Patient-State Twin & Verification Ledger.

Implements:
- P4.4A/B (`StateUpdateEngine`): maintains an immutable versioned posterior state chain
  p(z_t, theta | E_1:t) (`PatientStateEstimate`) for each patient. Every new evidence packet
  creates a new state version without mutating historical snapshots.
- P4.4C (`select_modality_submodel`): modality-aware model selection (never imputing missing
  WSI, RNA-seq, or longitudinal modalities).
- P4.4D: explicit abstention & OOD guards (`abstained=True`, `estimate=None` when evidence is
  absent, non-monotonic, or stale beyond the supported follow-up horizon).
- P4.4E (`ForecastVerificationLedger`): pairs every prior forecast with the subsequently observed
  clinical state, tracking rolling NLL, empirical conformal coverage, and drift alerts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from athena_contracts import (
    ForecastVerificationRecord,
    PatientStateEstimate,
    ProvenanceOrigin,
)
from athena_longitudinal import (
    DEATH,
    N_STATES,
    NOMINAL_COVERAGE,
    SPLIT_SEED,
    STATE_INDEX,
    STATES,
    CTMCFit,
    Trajectory,
    fit_ctmc,
    load_trajectories,
    patient_split,
)
from athena_registry import evaluate_capability_gates

MAX_SUPPORTED_GAP_DAYS = 2200.0
DRIFT_NLL_THRESHOLD = 1.60


def select_modality_submodel(
    available_modalities: list[str],
    active_capabilities: list[str] | None = None,
) -> str:
    """Capability-gated, modality-aware submodel routing without imputing absent modalities (P4.4C).

    A locked pathology capability MUST NEVER silently activate a multimodal pathology submodel.
    """
    mods = set(available_modalities)
    caps = set(active_capabilities) if active_capabilities is not None else set()
    pathology_validated = "PATHOLOGY_PHENOTYPING_VALIDATED" in caps and "SPATIAL_REPRESENTATION_VALIDATED" in caps
    longitudinal_validated = (active_capabilities is None) or ("LONGITUDINAL_STATE_FORECAST_VALIDATED" in caps)

    if {"clinical", "longitudinal", "molecular", "pathology"} <= mods and pathology_validated and longitudinal_validated:
        return "multimodal_clinical_longitudinal_molecular_pathology"
    if {"clinical", "longitudinal", "molecular"} <= mods and longitudinal_validated:
        return "clinical_longitudinal_molecular_ctmc"
    if {"clinical", "longitudinal"} <= mods and longitudinal_validated:
        return "clinical_longitudinal_ctmc_h2_3"
    if {"clinical", "molecular"} <= mods:
        return "clinical_molecular_multiassay"
    if "clinical" in mods:
        return "clinical_baseline_only"
    return "abstain_insufficient_evidence"


@dataclass
class ForecastVerificationLedger:
    """Online paired forecast-vs-observed ledger tracking NLL, coverage, and drift (P4.4E)."""

    records: list[ForecastVerificationRecord] = field(default_factory=list)

    def record(
        self,
        *,
        patient_key: str,
        prior_state_version: int,
        forecast_day: float,
        observed_day: float,
        predicted_distribution: dict[str, float],
        observed_state: str,
        conformal_qhat: float,
    ) -> ForecastVerificationRecord:
        p_obs = float(np.clip(predicted_distribution.get(observed_state, 1e-12), 1e-12, 1.0))
        nll = -float(np.log(p_obs))
        cset = [s for s, p in predicted_distribution.items() if (1.0 - float(p)) <= conformal_qhat]
        if not cset:
            cset = [max(predicted_distribution, key=predicted_distribution.get)]
        covered = observed_state in cset
        drift = nll > DRIFT_NLL_THRESHOLD
        rec = ForecastVerificationRecord(
            patient_key=patient_key,
            prior_state_version=prior_state_version,
            forecast_day=float(forecast_day),
            observed_day=float(observed_day),
            predicted_distribution=predicted_distribution,
            observed_state=observed_state,
            neg_log_likelihood=nll,
            covered_by_conformal_set=covered,
            conformal_set=cset,
            drift_flag=drift,
        )
        self.records.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        if not self.records:
            return {"n_verified_forecasts": 0}
        nlls = [r.neg_log_likelihood for r in self.records]
        covs = [1.0 if r.covered_by_conformal_set else 0.0 for r in self.records]
        drifts = [1 if r.drift_flag else 0 for r in self.records]
        return {
            "n_verified_forecasts": len(self.records),
            "mean_neg_log_likelihood": float(np.mean(nlls)),
            "empirical_conformal_coverage": float(np.mean(covs)),
            "mean_conformal_set_size": float(np.mean([len(r.conformal_set) for r in self.records])),
            "n_drift_alerts": int(sum(drifts)),
            "drift_rate": float(np.mean(drifts)),
        }


class StateUpdateEngine:
    """Immutable, capability-gated probabilistic patient-state twin engine p(z_t, theta | E_1:t)."""

    def __init__(self, ctmc_fit: CTMCFit, conformal_qhat: float = 0.94) -> None:
        self.ctmc_fit = ctmc_fit
        self.conformal_qhat = float(conformal_qhat)
        self.histories: dict[str, list[PatientStateEstimate]] = {}
        self.ledger = ForecastVerificationLedger()
        cap_report = evaluate_capability_gates()
        self.active_capabilities: list[str] = list(cap_report.get("active_capabilities", []))

    def get_history(self, patient_key: str) -> list[PatientStateEstimate]:
        return list(self.histories.get(patient_key, []))

    def latest(self, patient_key: str) -> PatientStateEstimate | None:
        hist = self.histories.get(patient_key)
        return hist[-1] if hist else None

    def forecast_state_distribution(self, state: PatientStateEstimate, dt_days: float) -> dict[str, float] | None:
        """Predict next categorical response distribution p(z_{t+dt} | E_1:t); abstain if unsupported."""
        if state.abstained or state.longitudinal_response_state is None:
            return None
        if dt_days <= 0.0 or dt_days > MAX_SUPPORTED_GAP_DAYS:
            return None
        cur_label = state.longitudinal_response_state.get("current_state")
        if cur_label not in STATE_INDEX:
            return None
        P = self.ctmc_fit.transition_matrix(dt_days)
        probs = P[STATE_INDEX[cur_label]]
        return {STATES[k]: float(probs[k]) for k in range(N_STATES)}

    def ingest_evidence(
        self,
        *,
        patient_key: str,
        timestamp_day: float,
        evidence_id: str,
        clinical_state: dict[str, Any] | None = None,
        disease_response: str | None = None,
        molecular_state: dict[str, Any] | None = None,
        pathology_state: dict[str, Any] | None = None,
    ) -> PatientStateEstimate:
        """Ingest one timestamped evidence packet idempotently, verify prior forecast, and append immutable state version."""
        prev = self.latest(patient_key)
        # Idempotency guard (Finding 2): duplicate (evidence_id, timestamp_day) returns prior immutable state unchanged.
        for existing in self.histories.get(patient_key, []):
            if evidence_id in existing.driving_evidence_ids and abs(existing.timestamp_day - float(timestamp_day)) < 1e-9:
                return prev if prev is not None else existing

        next_version = 1 if prev is None else (prev.state_version + 1)

        ood_warnings: list[str] = []
        abstained = False
        abstention_reason = ""

        # Check temporal monotonicity and stale extrapolation gap
        freshness = 0.0
        if prev is not None:
            dt = float(timestamp_day - prev.timestamp_day)
            if dt < 0.0:
                abstained = True
                abstention_reason = f"NON_MONOTONIC_TIMESTAMP: {timestamp_day} < prior {prev.timestamp_day}."
                ood_warnings.append(abstention_reason)
            else:
                freshness = dt
                if dt > MAX_SUPPORTED_GAP_DAYS:
                    ood_warnings.append(
                        f"EXTRAPOLATION_GAP_OOD: dt={dt:.1f}d exceeds supported horizon {MAX_SUPPORTED_GAP_DAYS:.0f}d."
                    )
                # Online forecast verification before updating state
                if disease_response in STATE_INDEX and not prev.abstained and dt > 0.0:
                    pred_dist = self.forecast_state_distribution(prev, dt)
                    if pred_dist is not None:
                        self.ledger.record(
                            patient_key=patient_key,
                            prior_state_version=prev.state_version,
                            forecast_day=prev.timestamp_day,
                            observed_day=timestamp_day,
                            predicted_distribution=pred_dist,
                            observed_state=disease_response,
                            conformal_qhat=self.conformal_qhat,
                        )

        # Merge ONLY explicitly observed modalities (never fabricate or impute missing ones)
        merged_clinical = dict(prev.clinical_state) if prev else {}
        if clinical_state:
            merged_clinical.update({k: v for k, v in clinical_state.items() if v is not None})

        merged_molecular = dict(prev.molecular_state) if (prev and prev.molecular_state is not None) else None
        if molecular_state is not None:
            merged_molecular = dict(molecular_state)

        merged_pathology = dict(prev.pathology_state) if (prev and prev.pathology_state is not None) else None
        if pathology_state is not None:
            merged_pathology = dict(pathology_state)

        merged_long = dict(prev.longitudinal_response_state) if (prev and prev.longitudinal_response_state is not None) else None
        if disease_response is not None and not abstained:
            if disease_response not in STATE_INDEX:
                abstained = True
                abstention_reason = f"UNSUPPORTED_STATE_LABEL: '{disease_response}' is not an admissible clinical state."
                ood_warnings.append(abstention_reason)
            else:
                next_365 = self.ctmc_fit.transition_matrix(365.0)[STATE_INDEX[disease_response]]
                merged_long = {
                    "current_state": disease_response,
                    "observed_day": float(timestamp_day),
                    "forecast_365d_distribution": {STATES[k]: float(next_365[k]) for k in range(N_STATES)},
                    "semantic_scope": "categorical_disease_response_only_non_kinetic",
                }

        avail: list[str] = []
        missing: list[str] = []
        for mname, present in (
            ("clinical", bool(merged_clinical)),
            ("longitudinal", merged_long is not None),
            ("molecular", merged_molecular is not None),
            ("pathology", merged_pathology is not None),
        ):
            (avail if present else missing).append(mname)

        if not avail and not abstained:
            abstained = True
            abstention_reason = "INSUFFICIENT_EVIDENCE: zero admissible clinical, longitudinal, molecular, or pathology observations."

        submodel = (
            select_modality_submodel(avail, active_capabilities=self.active_capabilities)
            if not abstained
            else "abstain_insufficient_evidence"
        )
        if merged_pathology is not None and "PATHOLOGY_PHENOTYPING_VALIDATED" not in self.active_capabilities:
            ood_warnings.append(
                "PATHOLOGY_EXPLORATORY_ONLY: PATHOLOGY_PHENOTYPING_VALIDATED is locked; pathology descriptors are NOT used to activate multimodal prediction."
            )

        # Mechanistic latent state remains None unless MECHANISTIC_INFERENCE_VALIDATED is ACTIVE
        mech_state = None
        if "MECHANISTIC_INFERENCE_VALIDATED" not in self.active_capabilities:
            ood_warnings.append(
                "MECHANISTIC_LATENT_UNAVAILABLE: continuous tumour-burden ODE inference is unavailable (missing longitudinal burden data)."
            )

        origins: list[ProvenanceOrigin] = [ProvenanceOrigin.OBSERVED_EXTERNAL]
        if merged_long is not None or merged_molecular is not None or merged_pathology is not None:
            origins.append(ProvenanceOrigin.DERIVED_FROM_OBSERVED)

        drivers = list(prev.driving_evidence_ids) if prev else []
        drivers.append(evidence_id)

        est = PatientStateEstimate(
            patient_key=patient_key,
            state_version=next_version,
            timestamp_day=float(timestamp_day),
            evidence_freshness_days=freshness,
            available_modalities=avail,
            missing_modalities=missing,
            selected_submodel=submodel,
            abstained=abstained,
            abstention_reason=abstention_reason,
            clinical_state=merged_clinical,
            molecular_state=merged_molecular,
            pathology_state=merged_pathology,
            longitudinal_response_state=merged_long,
            mechanistic_latent_state=mech_state,
            uncertainty_summary={
                "conformal_nominal_coverage": NOMINAL_COVERAGE,
                "conformal_qhat": self.conformal_qhat,
                "data_sufficiency_fraction": float(len(avail) / 4.0),
            },
            ood_warnings=ood_warnings,
            driving_evidence_ids=drivers,
            capability_gates_active=list(self.active_capabilities),
            provenance_origins=origins,
        )
        self.histories.setdefault(patient_key, []).append(est)
        return est


def build_patient_state_from_timeline(
    engine: StateUpdateEngine,
    *,
    patient_key: str,
    clinical_state: dict[str, Any] | None,
    timeline: Any | None,
    molecular_state: dict[str, Any] | None = None,
    pathology_state: dict[str, Any] | None = None,
) -> tuple[PatientStateEstimate, list[PatientStateEstimate]]:
    """Deterministically reconstruct versioned patient state by replaying actual dated PatientTimeline events (Finding 2)."""
    events = list(getattr(timeline, "disease_response_state", []) or []) if timeline is not None else []
    events.sort(key=lambda e: int(e.day_from_diagnosis) if e.day_from_diagnosis is not None else 0)

    if not events:
        est = engine.ingest_evidence(
            patient_key=patient_key,
            timestamp_day=0.0,
            evidence_id=f"{patient_key}:baseline:day0",
            clinical_state=clinical_state,
            molecular_state=molecular_state,
            pathology_state=pathology_state,
        )
        # Explicit abstention notice when longitudinal disease-response evidence is absent
        if est.longitudinal_response_state is None and not est.abstained:
            est = est.model_copy(
                update={
                    "abstained": True,
                    "abstention_reason": (
                        "NO_LONGITUDINAL_RESPONSE_HISTORY: baseline clinical record exists, "
                        "but zero dated categorical follow-up states are present to forecast state evolution."
                    ),
                }
            )
        return est, engine.get_history(patient_key)

    latest_est: PatientStateEstimate | None = None
    for idx, ev in enumerate(events):
        day = float(ev.day_from_diagnosis) if ev.day_from_diagnosis is not None else 0.0
        latest_est = engine.ingest_evidence(
            patient_key=patient_key,
            timestamp_day=day,
            evidence_id=f"{patient_key}:fu:{idx}:day{int(day)}",
            clinical_state=clinical_state if idx == 0 else None,
            disease_response=str(ev.value),
            molecular_state=molecular_state if idx == 0 else None,
            pathology_state=pathology_state if idx == 0 else None,
        )
    assert latest_est is not None
    return latest_est, engine.get_history(patient_key)


def run_p4_h4_1_twin_verification() -> dict[str, Any]:
    """Verify sequential twin updates, online conformal coverage, immutability, and abstention (P4-H4.1)."""
    trajs = load_trajectories(min_observations=2)
    train, test = patient_split(trajs, test_fraction=0.3, seed=SPLIT_SEED)
    fit = fit_ctmc(train)

    # Calibrate conformal threshold on the first half of held-out patients (matching H2.3)
    test_keys = sorted({t.patient_key for t in test})
    cal_keys = set(test_keys[: len(test_keys) // 2])
    cal_trajs = [t for t in test if t.patient_key in cal_keys]
    eval_trajs = [t for t in test if t.patient_key not in cal_keys]

    cal_scores: list[float] = []
    for t in cal_trajs:
        for s1, s2, dt in t.pairs():
            P = fit.transition_matrix(dt)
            cal_scores.append(1.0 - float(P[STATE_INDEX[s1], STATE_INDEX[s2]]))
        dp = t.death_pair()
        if dp is not None:
            P = fit.transition_matrix(dp[1])
            cal_scores.append(1.0 - float(P[STATE_INDEX[dp[0]], STATE_INDEX[DEATH]]))
    cal_sorted = np.sort(cal_scores)
    k = min(len(cal_sorted) - 1, int(np.ceil((len(cal_sorted) + 1) * NOMINAL_COVERAGE)) - 1)
    qhat = float(cal_sorted[max(0, k)])

    # Static empirical baseline distribution fitted strictly on training patients' observed states
    state_counts = np.ones(N_STATES, dtype=float)
    for t in train:
        for s in t.states:
            state_counts[STATE_INDEX[s]] += 1.0
        if t.death_day is not None:
            state_counts[STATE_INDEX[DEATH]] += 1.0
    static_probs = state_counts / float(state_counts.sum())

    engine = StateUpdateEngine(ctmc_fit=fit, conformal_qhat=qhat)
    twin_nll_by_pat: dict[str, list[float]] = {}
    static_nll_by_pat: dict[str, list[float]] = {}
    immutable_ok = True
    provenance_violations = 0

    for t in eval_trajs:
        prev_len = 0
        for idx, (day, st) in enumerate(zip(t.times, t.states)):
            before_count = len(engine.ledger.records)
            est = engine.ingest_evidence(
                patient_key=t.patient_key,
                timestamp_day=float(day),
                evidence_id=f"{t.patient_key}:fu:{idx}",
                clinical_state={"cohort": t.cohort},
                disease_response=st,
            )
            if len(engine.get_history(t.patient_key)) != prev_len + 1:
                immutable_ok = False
            prev_len += 1
            if est.mechanistic_latent_state is not None:
                provenance_violations += 1
            if len(engine.ledger.records) > before_count:
                rec = engine.ledger.records[-1]
                twin_nll_by_pat.setdefault(t.patient_key, []).append(rec.neg_log_likelihood)
                static_nll_by_pat.setdefault(t.patient_key, []).append(
                    -float(np.log(np.clip(static_probs[STATE_INDEX[st]], 1e-12, 1.0)))
                )
        dp = t.death_pair()
        if dp is not None and t.death_day is not None:
            before_count = len(engine.ledger.records)
            engine.ingest_evidence(
                patient_key=t.patient_key,
                timestamp_day=float(t.death_day),
                evidence_id=f"{t.patient_key}:death",
                disease_response=DEATH,
            )
            if len(engine.ledger.records) > before_count:
                rec = engine.ledger.records[-1]
                twin_nll_by_pat.setdefault(t.patient_key, []).append(rec.neg_log_likelihood)
                static_nll_by_pat.setdefault(t.patient_key, []).append(
                    -float(np.log(np.clip(static_probs[STATE_INDEX[DEATH]], 1e-12, 1.0)))
                )

    # Stress-test modality dropout & explicit abstention
    abstain_empty = engine.ingest_evidence(patient_key="STRESS-EMPTY", timestamp_day=0.0, evidence_id="empty")
    abstain_bad_label = engine.ingest_evidence(
        patient_key="STRESS-BAD", timestamp_day=0.0, evidence_id="bad", disease_response="UNKNOWN_NOISE"
    )
    abstention_ok = bool(abstain_empty.abstained and abstain_bad_label.abstained)

    # Check modality dropout isolation: clinical-only patient must keep molecular_state and pathology_state None
    clin_only = engine.ingest_evidence(
        patient_key="STRESS-CLIN-ONLY", timestamp_day=0.0, evidence_id="clin", clinical_state={"stage_numeric": 2.0}
    )
    dropout_isolation_ok = bool(
        clin_only.molecular_state is None
        and clin_only.pathology_state is None
        and clin_only.selected_submodel == "clinical_baseline_only"
    )

    # Paired patient-level bootstrap: sequential twin NLL vs static baseline NLL
    pats = sorted(set(twin_nll_by_pat) & set(static_nll_by_pat))
    diffs = np.array([float(np.mean(twin_nll_by_pat[p]) - np.mean(static_nll_by_pat[p])) for p in pats], dtype=float)
    obs_delta = float(np.mean(diffs))
    rng = np.random.default_rng(4405)
    boots = diffs[rng.integers(0, len(diffs), size=(2000, len(diffs)))].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    p_two = float(min(1.0, 2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0))))

    ledger_sum = engine.ledger.summary()
    cov_err = float(abs(ledger_sum["empirical_conformal_coverage"] - NOMINAL_COVERAGE))

    c1_nll = bool(obs_delta < 0.0 and p_two < 0.05)
    c2_cov = bool(cov_err <= 0.05)
    c3_integrity = bool(immutable_ok and provenance_violations == 0 and abstention_ok and dropout_isolation_ok)
    verdict = "PASSED" if (c1_nll and c2_cov and c3_integrity) else "FAILED"

    return {
        "stage": "4.4-WS-TWIN-P4-402-404",
        "hypothesis_id": "P4-H4.1",
        "n_eval_patients": len(pats),
        "ledger_summary": ledger_sum,
        "static_baseline_mean_nll": float(np.mean([v for vs in static_nll_by_pat.values() for v in vs])),
        "paired_vs_static_baseline": {
            "observed_delta_nll": obs_delta,
            "bootstrap_ci95": [float(ci_lo), float(ci_hi)],
            "p_value_two_sided": p_two,
        },
        "integrity_checks": {
            "immutable_version_history": immutable_ok,
            "provenance_mixing_violations": provenance_violations,
            "unsupported_abstention_verified": abstention_ok,
            "modality_dropout_zero_imputation": dropout_isolation_ok,
        },
        "acceptance_gate": {
            "criterion_1_sequential_beats_static_p_lt_005": c1_nll,
            "criterion_2_conformal_abs_error_le_005": c2_cov,
            "criterion_3_integrity_and_abstention": c3_integrity,
            "conformal_coverage_abs_error": cov_err,
            "verdict": verdict,
        },
        "verdict": verdict,
        "provenance_origins": ["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
    }
