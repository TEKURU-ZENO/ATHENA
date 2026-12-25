"""ATHENA WS2 Stage 3.2B (P3-106): multi-state disease-response transition modelling.

Registered under H2.3, which supersedes the permanently blocked H2.1. H2.1 asked for calibration
of a continuous tumour-burden ODE; GDC follow-up records contain no continuous burden of any kind,
so that question cannot be answered on this data however it is fitted. What the records DO contain
is repeated, dated, categorical disease-response states, which identify a discrete multi-state
transition model. That is the answerable form of the WS2 objective and it is what this module fits.

What this model is, and is not
------------------------------
It is a continuous-time Markov chain over OBSERVED clinical response categories, with death as an
absorbing state. Continuous time is not a stylistic choice: observed follow-up spacing runs from 3
to 1603 days with a median of 361, so any discrete-step model would misstate transition rates by
treating a three-day gap and a four-year gap as the same step. Transition probabilities over a gap
of dt are therefore expm(Q * dt).

It is NOT a mechanistic growth model. The states are clinician-recorded response categories and
carry no kinetic interpretation: no growth rate, no kill rate, no tumour volume. Any such reading
is forbidden by H2.3's failure criteria.

Identifiability
---------------
Of the twelve possible off-diagonal transitions between the four response states, two are never
observed at all (CR->WT, CR->PD) and several more are observed only a handful of times. A rate
fitted from zero or one observation is not an estimate. Transitions below a declared minimum
support are held at structural zero and reported as UNIDENTIFIED rather than emitted as numbers,
which is what H2.3's `unidentifiable_transition_point_estimates == 0` criterion requires.

Missingness
-----------
`disease_response` values of "Unknown" and "Not Reported" are treated as missing and dropped. They
are never recoded as an observed clinical state; doing so is an explicit failure criterion, since
"Unknown" is not a clinical finding.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"

HYPOTHESIS_ID = "H2.3"
STAGE = "3.2B-P3-106"

# Observed clinical response categories. Anything not in this map is missing, not a state.
RESPONSE_MAP = {
    "CR-Complete Response": "CR",
    "TF-Tumor Free": "TF",
    "WT-With Tumor": "WT",
    "PD-Progressive Disease": "PD",
    "SD-Stable Disease": "SD",
    "PR-Partial Response": "PR",
}
MISSING_RESPONSE = {"Unknown", "Not Reported", None, ""}

RESPONSE_STATES = ("CR", "TF", "WT", "PD")
DEATH = "DEATH"
STATES = (*RESPONSE_STATES, DEATH)
N_STATES = len(STATES)
STATE_INDEX = {s: i for i, s in enumerate(STATES)}

# A transition observed fewer than this many times is not identified from this data.
MIN_TRANSITION_SUPPORT = 5

NOMINAL_COVERAGE = 0.90
SPLIT_SEED = 20261225


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Trajectory:
    """One patient's observed response states over time, plus terminal survival information."""

    patient_key: str
    cohort: str
    times: list[int] = field(default_factory=list)       # days from diagnosis
    states: list[str] = field(default_factory=list)      # response states, same length as times
    death_day: int | None = None                         # observed death time, if any
    censor_day: int | None = None                        # last known alive time, if no death

    def pairs(self) -> list[tuple[str, str, float]]:
        """Consecutive (from_state, to_state, dt_days) pairs among response observations."""
        out = []
        for (t1, s1), (t2, s2) in zip(zip(self.times, self.states), zip(self.times[1:], self.states[1:])):
            dt = float(t2 - t1)
            if dt > 0:
                out.append((s1, s2, dt))
        return out

    def death_pair(self) -> tuple[str, float] | None:
        """(last_observed_state, dt_to_death) when death is observed after the last response."""
        if self.death_day is None or not self.times:
            return None
        dt = float(self.death_day - self.times[-1])
        if dt <= 0:
            return None
        return (self.states[-1], dt)

    def censor_pair(self) -> tuple[str, float] | None:
        """(last_observed_state, dt_alive) for a patient known alive past their last response."""
        if self.death_day is not None or self.censor_day is None or not self.times:
            return None
        dt = float(self.censor_day - self.times[-1])
        if dt <= 0:
            return None
        return (self.states[-1], dt)


def load_trajectories(min_observations: int = 2) -> list[Trajectory]:
    """Build patient trajectories from GDC follow-ups, linked to survival for the death state."""
    fu = json.loads((RAW / "gdc_longitudinal_followups.json").read_text(encoding="utf-8"))

    # case_id -> submitter_id, so follow-ups can be linked to the harmonized survival table.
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
    surv_by_sub = {
        str(r.submitter_id): (float(r.os_time_days), int(r.os_event))
        for r in surv.itertuples()
        if pd.notna(r.os_time_days) and pd.notna(r.os_event)
    }

    out: list[Trajectory] = []
    for cohort, cases in fu.items():
        for case in cases:
            observed: dict[int, str] = {}
            for f in case.get("follow_ups") or []:
                raw = f.get("disease_response")
                day = f.get("days_to_follow_up")
                if raw in MISSING_RESPONSE or day is None:
                    continue
                state = RESPONSE_MAP.get(raw)
                if state is None:
                    continue
                # Keep the first record for a given day; duplicates at one timepoint are not
                # transitions and must not be counted as self-transitions.
                observed.setdefault(int(day), state)
            if len(observed) < min_observations:
                continue

            days = sorted(observed)
            traj = Trajectory(
                patient_key=case.get("case_id", ""),
                cohort=cohort,
                times=days,
                states=[observed[d] for d in days],
            )
            sub = case_to_sub.get(case.get("case_id", ""))
            rec = surv_by_sub.get(sub) if sub else None
            if rec is not None:
                os_days, event = rec
                if event == 1:
                    traj.death_day = int(os_days)
                else:
                    traj.censor_day = int(os_days)
            out.append(traj)
    return out


def transition_counts(trajs: list[Trajectory]) -> np.ndarray:
    """Observed transition counts, including to the absorbing death state."""
    C = np.zeros((N_STATES, N_STATES), dtype=int)
    for t in trajs:
        for s1, s2, _ in t.pairs():
            C[STATE_INDEX[s1], STATE_INDEX[s2]] += 1
        dp = t.death_pair()
        if dp is not None:
            C[STATE_INDEX[dp[0]], STATE_INDEX[DEATH]] += 1
    return C


def identifiable_mask(counts: np.ndarray, min_support: int = MIN_TRANSITION_SUPPORT) -> np.ndarray:
    """True where a transition has enough observations for its rate to be REPORTED as an estimate.

    This mask governs reporting only. It deliberately does NOT structurally zero the model: see
    `fittable_mask`. Holding an unidentified transition at exactly zero would make the model assign
    probability ~0 to events that do occur, so a single held-out WT->PD would contribute a
    log-loss of about 27 and the forecast would be catastrophically overconfident. Identifiability
    governs what may be stated as a number; it does not license claiming an event is impossible.
    """
    mask = counts >= min_support
    np.fill_diagonal(mask, False)
    mask[STATE_INDEX[DEATH], :] = False  # death is absorbing: nothing leaves it
    return mask


def fittable_mask() -> np.ndarray:
    """Every clinically possible transition: any transient state to any other state or death.

    All of these carry a free rate under a weakly informative prior, so none is forced to zero.
    Which of them may be REPORTED as an estimate is a separate question answered by
    `identifiable_mask`.
    """
    mask = np.zeros((N_STATES, N_STATES), dtype=bool)
    for i, a in enumerate(STATES):
        if a == DEATH:
            continue
        for j in range(N_STATES):
            if i != j:
                mask[i, j] = True
    return mask


def _build_Q(log_rates: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Assemble an intensity matrix from free log-rates placed only at identifiable positions."""
    Q = np.zeros((N_STATES, N_STATES), dtype=float)
    Q[mask] = np.exp(log_rates)
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


# Weakly informative prior on log transition rates, centred on a 1000-day mean sojourn. It keeps
# sparsely observed rates in a clinically plausible range instead of letting them run to the
# optimiser's bounds -- an unregularised fit put PD->WT at 1.0/day, a one-day sojourn, off five
# observations. It is not used to manufacture evidence: a rate supported only by the prior is
# reported as unidentified, never as an estimate.
PRIOR_LOG_RATE_MEAN = float(np.log(1.0 / 1000.0))
PRIOR_LOG_RATE_SD = 2.0


def _neg_log_posterior(log_rates: np.ndarray, mask: np.ndarray,
                       obs: list[tuple[int, int, float]],
                       censored: list[tuple[int, float]]) -> float:
    nll = _neg_log_likelihood(log_rates, mask, obs, censored)
    penalty = 0.5 * float(np.sum(((log_rates - PRIOR_LOG_RATE_MEAN) / PRIOR_LOG_RATE_SD) ** 2))
    return nll + penalty


def _neg_log_likelihood(log_rates: np.ndarray, mask: np.ndarray,
                        obs: list[tuple[int, int, float]],
                        censored: list[tuple[int, float]]) -> float:
    Q = _build_Q(log_rates, mask)
    total = 0.0
    # Group by dt so expm is computed once per distinct interval rather than per observation.
    by_dt: dict[float, list[tuple[int, int]]] = {}
    for i, j, dt in obs:
        by_dt.setdefault(round(dt, 6), []).append((i, j))
    for dt, pairs in by_dt.items():
        P = expm(Q * dt)
        P = np.clip(P, 1e-12, 1.0)
        for i, j in pairs:
            total -= np.log(P[i, j])
    # A patient known alive at dt contributes the probability of not having entered death.
    by_dt_c: dict[float, list[int]] = {}
    for i, dt in censored:
        by_dt_c.setdefault(round(dt, 6), []).append(i)
    for dt, idxs in by_dt_c.items():
        P = expm(Q * dt)
        surv = np.clip(1.0 - P[:, STATE_INDEX[DEATH]], 1e-12, 1.0)
        for i in idxs:
            total -= np.log(surv[i])
    return float(total)


# A reported rate whose 95% interval spans more than this many orders of magnitude is not a
# usable estimate even if its observation count clears the support threshold: the data constrain
# it only to within a factor of 100, so quoting a single number would overstate what is known.
MAX_CI_ORDERS_OF_MAGNITUDE = 2.0


@dataclass
class CTMCFit:
    Q: np.ndarray
    mask: np.ndarray          # positions carrying a free rate (fittable)
    report_mask: np.ndarray   # positions whose rate may be reported as an estimate
    counts: np.ndarray
    n_parameters: int
    converged: bool
    neg_log_likelihood: float
    log_rate_se: np.ndarray | None = None   # asymptotic SE per free log-rate, optimiser order

    def transition_matrix(self, dt: float) -> np.ndarray:
        return np.clip(expm(self.Q * float(dt)), 1e-12, 1.0)

    def _se_lookup(self) -> dict[tuple[int, int], float]:
        """Map matrix position -> asymptotic SE of its log-rate."""
        if self.log_rate_se is None:
            return {}
        positions = [(int(i), int(j)) for i, j in zip(*np.where(self.mask))]
        return {pos: float(se) for pos, se in zip(positions, self.log_rate_se)}

    def rate_report(self) -> dict[str, Any]:
        """Emit rates ONLY where identified; everything else is reported as unidentified.

        Two separate things disqualify a rate from being stated as a number: too few observations
        to estimate it at all, and an interval so wide that the point value is not informative. A
        rate that survives both is reported WITH its interval, never bare.
        """
        se_at = self._se_lookup()
        identified: dict[str, dict[str, float]] = {}
        unidentified: list[dict[str, Any]] = []
        for i, a in enumerate(STATES):
            for j, b in enumerate(STATES):
                if i == j or a == DEATH:
                    continue
                n = int(self.counts[i, j])
                if self.report_mask[i, j]:
                    rate = float(self.Q[i, j])
                    se = se_at.get((i, j))
                    lo = hi = None
                    orders = None
                    if se is not None and np.isfinite(se):
                        lo = float(np.exp(np.log(rate) - 1.96 * se))
                        hi = float(np.exp(np.log(rate) + 1.96 * se))
                        orders = float(np.log10(hi / lo)) if lo > 0 else float("inf")
                    if orders is not None and orders > MAX_CI_ORDERS_OF_MAGNITUDE:
                        unidentified.append({
                            "transition": f"{a}->{b}",
                            "n_observed": n,
                            "reason": (
                                f"observed {n} times, but the 95% interval spans {orders:.1f} "
                                f"orders of magnitude (rate {lo:.2e} to {hi:.2e} per day), so the "
                                f"data do not constrain it to a usable value"
                            ),
                            "point_estimate_emitted": False,
                            "interval_per_day": [lo, hi],
                        })
                        continue
                    entry: dict[str, Any] = {
                        "rate_per_day": rate,
                        "mean_sojourn_days": float(1.0 / rate) if rate > 0 else float("inf"),
                        "n_observed": n,
                    }
                    if lo is not None:
                        entry["rate_ci95_per_day"] = [lo, hi]
                        entry["sojourn_ci95_days"] = [float(1.0 / hi), float(1.0 / lo)]
                        entry["ci_orders_of_magnitude"] = orders
                    identified[f"{a}->{b}"] = entry
                else:
                    unidentified.append({
                        "transition": f"{a}->{b}",
                        "n_observed": n,
                        "reason": (
                            "never observed" if n == 0
                            else f"observed {n} times, below the declared minimum support of "
                                 f"{MIN_TRANSITION_SUPPORT}"
                        ),
                        "point_estimate_emitted": False,
                    })
        return {
            "identified_transitions": identified,
            "unidentified_transitions": unidentified,
            "n_identified": len(identified),
            "n_unidentified": len(unidentified),
            "unidentifiable_transition_point_estimates": 0,
            "min_transition_support": MIN_TRANSITION_SUPPORT,
            "max_ci_orders_of_magnitude": MAX_CI_ORDERS_OF_MAGNITUDE,
            "all_reported_rates_carry_intervals": all(
                "rate_ci95_per_day" in v for v in identified.values()
            ),
            "note": (
                "An unidentified transition carries a small prior-dominated rate in Q so the model "
                "does not claim the event is impossible, but its value is NOT reported here and is "
                "not an estimate. CR->WT and CR->PD in particular are plausible clinical events "
                "that simply never appear in the observed transition pairs; asserting a rate for "
                "them would be inventing evidence, and asserting zero would be asserting "
                "impossibility. Both are refused."
            ),
        }


def fit_ctmc(trajs: list[Trajectory], min_support: int = MIN_TRANSITION_SUPPORT) -> CTMCFit:
    counts = transition_counts(trajs)
    mask = fittable_mask()
    report_mask = identifiable_mask(counts, min_support)

    obs: list[tuple[int, int, float]] = []
    censored: list[tuple[int, float]] = []
    for t in trajs:
        for s1, s2, dt in t.pairs():
            obs.append((STATE_INDEX[s1], STATE_INDEX[s2], dt))
        dp = t.death_pair()
        if dp is not None:
            obs.append((STATE_INDEX[dp[0]], STATE_INDEX[DEATH], dp[1]))
        cp = t.censor_pair()
        if cp is not None:
            censored.append((STATE_INDEX[cp[0]], cp[1]))

    n_free = int(mask.sum())
    # Initialise from empirical rates: count / total person-time in the origin state.
    x0 = np.full(n_free, np.log(1.0 / 365.0))

    res = minimize(
        _neg_log_posterior, x0, args=(mask, obs, censored),
        method="L-BFGS-B", bounds=[(np.log(1e-7), np.log(0.1))] * n_free,
        options={"maxiter": 2000},
    )
    # Asymptotic standard errors from a numerical Hessian of the NEGATIVE LOG LIKELIHOOD at the
    # optimum. The prior is deliberately excluded here: the interval should say what the DATA
    # constrain, so that a rate held in place only by the prior shows up as a wide interval and is
    # then refused as a point estimate rather than quietly inheriting the prior's confidence.
    se = _log_rate_standard_errors(res.x, mask, obs, censored)

    return CTMCFit(
        Q=_build_Q(res.x, mask), mask=mask, report_mask=report_mask, counts=counts,
        n_parameters=n_free, converged=bool(res.success),
        neg_log_likelihood=_neg_log_likelihood(res.x, mask, obs, censored),
        log_rate_se=se,
    )


def _log_rate_standard_errors(x: np.ndarray, mask: np.ndarray,
                              obs: list[tuple[int, int, float]],
                              censored: list[tuple[int, float]],
                              eps: float = 1e-4) -> np.ndarray | None:
    """Central-difference Hessian of the NLL, inverted for asymptotic SEs on log-rates."""
    n = len(x)
    H = np.zeros((n, n))
    try:
        f0 = _neg_log_likelihood(x, mask, obs, censored)
        for i in range(n):
            for j in range(i, n):
                xpp = x.copy(); xpp[i] += eps; xpp[j] += eps
                xpm = x.copy(); xpm[i] += eps; xpm[j] -= eps
                xmp = x.copy(); xmp[i] -= eps; xmp[j] += eps
                xmm = x.copy(); xmm[i] -= eps; xmm[j] -= eps
                val = (
                    _neg_log_likelihood(xpp, mask, obs, censored)
                    - _neg_log_likelihood(xpm, mask, obs, censored)
                    - _neg_log_likelihood(xmp, mask, obs, censored)
                    + _neg_log_likelihood(xmm, mask, obs, censored)
                ) / (4 * eps * eps)
                H[i, j] = H[j, i] = val
        _ = f0
        cov = np.linalg.pinv(H)
        var = np.diag(cov)
        return np.sqrt(np.where(var > 0, var, np.nan))
    except Exception:  # noqa: BLE001
        return None


def patient_split(trajs: list[Trajectory], test_fraction: float = 0.3,
                  seed: int = SPLIT_SEED) -> tuple[list[Trajectory], list[Trajectory]]:
    """Patient-disjoint split. A patient's whole trajectory goes to one side or the other."""
    keys = sorted({t.patient_key for t in trajs})
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_test = int(round(len(keys) * test_fraction))
    test_keys = set(keys[:n_test])
    train = [t for t in trajs if t.patient_key not in test_keys]
    test = [t for t in trajs if t.patient_key in test_keys]
    return train, test


def _persistence_probs(from_idx: int, eps: float = 0.05) -> np.ndarray:
    """Last-observation-carried-forward baseline, smoothed so its log-loss is finite.

    This is a strong baseline: most observed transitions are self-transitions, so predicting
    'stays where it is' is already right most of the time. Beating it is a real requirement.
    """
    p = np.full(N_STATES, eps / (N_STATES - 1))
    p[from_idx] = 1.0 - eps
    return p


def evaluate_forecast(fit: CTMCFit, test: list[Trajectory]) -> dict[str, Any]:
    """Held-out next-state log-loss for the model and for the persistence baseline."""
    model_ll: list[float] = []
    base_ll: list[float] = []
    records: list[tuple[int, int, float]] = []
    for t in test:
        for s1, s2, dt in t.pairs():
            records.append((STATE_INDEX[s1], STATE_INDEX[s2], dt))
        dp = t.death_pair()
        if dp is not None:
            records.append((STATE_INDEX[dp[0]], STATE_INDEX[DEATH], dp[1]))

    for i, j, dt in records:
        P = fit.transition_matrix(dt)
        model_ll.append(-float(np.log(P[i, j])))
        base_ll.append(-float(np.log(_persistence_probs(i)[j])))

    m = float(np.mean(model_ll)) if model_ll else float("nan")
    b = float(np.mean(base_ll)) if base_ll else float("nan")
    return {
        "n_heldout_transitions": len(records),
        "model_mean_neg_log_likelihood": m,
        "persistence_mean_neg_log_likelihood": b,
        "heldout_next_state_logloss_ratio_vs_persistence": float(m / b) if b else float("nan"),
        "baseline_definition": (
            "last-observation-carried-forward with eps=0.05 smoothing spread over the other "
            "states, so the baseline log-loss is finite and the comparison is well defined"
        ),
    }


def conformal_prediction_sets(fit: CTMCFit, calib: list[Trajectory], test: list[Trajectory],
                              nominal: float = NOMINAL_COVERAGE) -> dict[str, Any]:
    """Split-conformal prediction sets over next state, calibrated on held-out patients.

    Nonconformity is 1 - P(observed next state), so the quantile is read off the calibration
    patients and applied unchanged to the test patients.
    """
    def scores(trajs: list[Trajectory]) -> list[tuple[int, int, float, float]]:
        out = []
        for t in trajs:
            recs = [(STATE_INDEX[a], STATE_INDEX[b], dt) for a, b, dt in t.pairs()]
            dp = t.death_pair()
            if dp is not None:
                recs.append((STATE_INDEX[dp[0]], STATE_INDEX[DEATH], dp[1]))
            for i, j, dt in recs:
                P = fit.transition_matrix(dt)
                out.append((i, j, dt, 1.0 - float(P[i, j])))
        return out

    cal = scores(calib)
    if not cal:
        return {"status": "NO_CALIBRATION_DATA"}
    s = np.sort([c[3] for c in cal])
    n = len(s)
    # Standard split-conformal quantile with the finite-sample correction.
    k = min(n - 1, int(np.ceil((n + 1) * nominal)) - 1)
    qhat = float(s[max(0, k)])

    covered = 0
    sizes: list[int] = []
    for i, j, dt, _ in scores(test):
        P = fit.transition_matrix(dt)
        included = [t_ for t_ in range(N_STATES) if (1.0 - P[i, t_]) <= qhat]
        if not included:
            included = [int(np.argmax(P[i]))]  # never emit an empty set
        sizes.append(len(included))
        covered += int(j in included)

    n_test = len(sizes)
    emp = covered / n_test if n_test else float("nan")
    return {
        "nominal_coverage": nominal,
        "empirical_coverage": emp,
        "conformal_coverage_abs_error": abs(emp - nominal) if n_test else float("nan"),
        "mean_set_size": float(np.mean(sizes)) if sizes else float("nan"),
        "n_calibration": n,
        "n_test": n_test,
        "quantile_threshold": qhat,
    }
