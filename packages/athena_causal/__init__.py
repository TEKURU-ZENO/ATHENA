"""ATHENA WS4 Stage 3.4 (P3-110/111): positivity-gated counterfactuals and policy stability.

H4.1 -- a counterfactual that cannot be refused is not a claim, it is an assertion
----------------------------------------------------------------------------------
The audit's rule is that no causal claim may rest on predictive association alone. Two things stand
between an association and a counterfactual, and both are checkable:

  POSITIVITY / OVERLAP. A counterfactual asks what would happen under a treatment the patient did
  not receive. If nobody resembling that patient ever received it, the data cannot answer, and a
  model will still return a number. The overlap check compares the query's covariates against the
  region where the alternative treatment was actually observed, and refuses outside it.

  SENSITIVITY TO UNMEASURED CONFOUNDING. Even with overlap, an unmeasured confounder can explain an
  apparent effect. Tan's marginal sensitivity model asks how strongly such a confounder would have
  to act -- Gamma, an odds-ratio bound on how far true treatment odds may depart from the estimated
  propensity -- before the effect's interval includes zero. That tipping point Gamma* is the claim's
  fragility: Gamma* = 1.4 means a confounder shifting treatment odds by 40% destroys it.

H4.1's criterion is `positivity_violations_unblocked == 0`, so this module is built so the number
is zero BY CONSTRUCTION rather than by audit: the only way to obtain a counterfactual is
`issue_counterfactual`, which computes both diagnostics first and returns a REFUSAL carrying the
reason whenever overlap fails or Gamma* <= 1.05. There is no unguarded path, which is the point --
a gate reachable only when someone remembers to call it is not a gate.

H4.2 -- disagreement measured where the data can settle it
-----------------------------------------------------------
Phase 2.4 found cross-seed action disagreement of 0.855: two offline-RL agents trained on the same
data with different seeds chose different doses for 85.5% of states. That is not a tuning problem.
Offline RL is asked for the best action at every state, including states the behaviour policy
almost never visited, where the Q-values are extrapolation and the seed decides.

The fix is to stop asking. Support-aware evaluation separates states the data can settle from
states it cannot: a k-nearest-neighbour estimate of the behaviour action distribution gives each
state an effective sample size, and below a threshold the policy ABSTAINS instead of recommending.
Disagreement is then measured only where a recommendation was actually issued. The abstention rate
is reported alongside, because a policy that abstains everywhere would trivially agree with itself
and that must be visible rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

HYPOTHESIS_H41 = "H4.1"
HYPOTHESIS_H42 = "H4.2"
STAGE_H41 = "3.4-P3-110"
STAGE_H42 = "3.4-P3-111"

# v2.4 anchor from the frozen baseline registry.
V24_CQL_OBSERVABLE_DISAGREEMENT = 0.855

GAMMA_MIN_FOR_CLAIM = 1.05
OVERLAP_PERCENTILE = 5.0
MIN_NEIGHBOURS = 10
SUPPORT_ESS_THRESHOLD = 5.0
DISAGREEMENT_THRESHOLD = 0.25


# --------------------------------------------------------------------------------------
# H4.1: overlap and marginal sensitivity
# --------------------------------------------------------------------------------------

@dataclass
class OverlapDiagnostic:
    in_support: bool
    propensity: float
    support_low: float
    support_high: float
    n_reference: int
    reason: str = ""


def estimate_propensity(X: np.ndarray, treated: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Logistic propensity P(treated | X) by ridge-penalised Newton steps.

    Written out rather than imported so the penalty and convergence are explicit: a separating
    propensity model is exactly the case where overlap fails, and an unpenalised fit would diverge
    silently and report extreme propensities as if they were estimates.
    """
    Xa = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xa.shape[1])
    for _ in range(50):
        z = Xa @ w
        pr = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        W = np.clip(pr * (1 - pr), 1e-6, None)
        grad = Xa.T @ (treated - pr) - ridge * w
        H = -(Xa.T * W) @ Xa - ridge * np.eye(Xa.shape[1])
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        w_new = w - step
        if np.max(np.abs(w_new - w)) < 1e-8:
            w = w_new
            break
        w = w_new
    z = Xa @ w
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def check_overlap(x_query: np.ndarray, X_ref: np.ndarray, treated: np.ndarray,
                  target_treatment: int) -> OverlapDiagnostic:
    """Is the query inside the propensity region where the target treatment was observed?"""
    ps = estimate_propensity(X_ref, treated)
    arm = ps[treated == target_treatment]
    if len(arm) < MIN_NEIGHBOURS:
        return OverlapDiagnostic(
            False, float("nan"), float("nan"), float("nan"), int(len(arm)),
            f"only {len(arm)} reference patients received treatment {target_treatment}; "
            f"fewer than the {MIN_NEIGHBOURS} needed to define a support region",
        )
    lo = float(np.percentile(arm, OVERLAP_PERCENTILE))
    hi = float(np.percentile(arm, 100.0 - OVERLAP_PERCENTILE))

    Xa = np.column_stack([np.ones(len(X_ref)), X_ref])
    w, *_ = np.linalg.lstsq(Xa, np.log(np.clip(ps, 1e-6, 1 - 1e-6) / np.clip(1 - ps, 1e-6, None)),
                            rcond=None)
    zq = float(np.concatenate([[1.0], x_query]) @ w)
    pq = float(1.0 / (1.0 + np.exp(-np.clip(zq, -30, 30))))

    inside = bool(lo <= pq <= hi)
    return OverlapDiagnostic(
        inside, pq, lo, hi, int(len(arm)),
        "" if inside else (
            f"query propensity {pq:.3f} lies outside the central {100-2*OVERLAP_PERCENTILE:.0f}% "
            f"of the treated-arm propensity range [{lo:.3f}, {hi:.3f}]: no comparable patient "
            f"received treatment {target_treatment}"
        ),
    )


def marginal_sensitivity_tipping_point(
    y: np.ndarray, treated: np.ndarray, ps: np.ndarray,
    gamma_grid: np.ndarray | None = None, n_boot: int = 300, seed: int = 4101,
) -> dict[str, Any]:
    """Smallest Gamma at which the IPW effect interval first includes zero (Tan's MSM).

    Under the marginal sensitivity model the true propensity e~ satisfies
    1/Gamma <= [e~/(1-e~)] / [e/(1-e)] <= Gamma. The extremal weights within that set give the
    widest interval attainable at each Gamma, so walking Gamma upward until the interval covers
    zero finds the tipping point: the least confounding that would overturn the claim.
    """
    rng = np.random.default_rng(seed)
    gamma_grid = np.arange(1.0, 3.01, 0.05) if gamma_grid is None else gamma_grid
    ps = np.clip(ps, 1e-3, 1 - 1e-3)

    def _bounds(idx: np.ndarray, g: float) -> tuple[float, float]:
        yi, ti, pi = y[idx], treated[idx], ps[idx]
        odds = pi / (1 - pi)
        lo_e = (odds / g) / (1 + odds / g)
        hi_e = (odds * g) / (1 + odds * g)
        est = []
        # The extremes of the effect over the Gamma-ball are attained at the corners of the
        # per-unit propensity bounds, so evaluating both corners brackets the interval.
        for e_t, e_c in ((hi_e, lo_e), (lo_e, hi_e)):
            wt = ti / np.clip(e_t, 1e-6, None)
            wc = (1 - ti) / np.clip(1 - e_c, 1e-6, None)
            mt = float(np.sum(wt * yi) / max(np.sum(wt), 1e-9))
            mc = float(np.sum(wc * yi) / max(np.sum(wc), 1e-9))
            est.append(mt - mc)
        return min(est), max(est)

    n = len(y)
    all_idx = np.arange(n)
    point_lo, point_hi = _bounds(all_idx, 1.0)
    gamma_star: float | None = None
    curve: list[dict[str, float]] = []
    for g in gamma_grid:
        los, his = [], []
        for _ in range(n_boot):
            bi = rng.integers(0, n, n)
            if treated[bi].sum() < 5 or (1 - treated[bi]).sum() < 5:
                continue
            l, h = _bounds(bi, float(g))
            los.append(l)
            his.append(h)
        if not los:
            continue
        ci_lo = float(np.quantile(los, 0.025))
        ci_hi = float(np.quantile(his, 0.975))
        curve.append({"gamma": float(g), "ci_low": ci_lo, "ci_high": ci_hi})
        if ci_lo <= 0.0 <= ci_hi and gamma_star is None:
            gamma_star = float(g)
            break

    return {
        "point_estimate_interval_at_gamma_1": [point_lo, point_hi],
        "gamma_star": gamma_star,
        "gamma_star_found": gamma_star is not None,
        "max_gamma_searched": float(gamma_grid[-1]),
        "sensitivity_curve": curve,
        "interpretation": (
            "Gamma* is the smallest departure from the estimated propensity -- as an odds ratio -- "
            "at which the effect interval first includes zero. Larger is more robust; at or below "
            f"{GAMMA_MIN_FOR_CLAIM} the claim is too fragile to issue."
        ),
    }


@dataclass
class CounterfactualOutput:
    issued: bool
    refusal_reason: str = ""
    effect: float | None = None
    overlap: dict[str, Any] = field(default_factory=dict)
    sensitivity: dict[str, Any] = field(default_factory=dict)
    provenance_origin: str = "INFERRED_MECHANISTIC"


def issue_counterfactual(
    x_query: np.ndarray, X_ref: np.ndarray, treated: np.ndarray, y: np.ndarray,
    target_treatment: int = 1, seed: int = 4101,
) -> CounterfactualOutput:
    """The ONLY way to obtain a counterfactual effect here. Refuses rather than guesses.

    Both diagnostics run before any effect is computed, and the effect is attached only if both
    pass. A refusal is a first-class result carrying its reason, not an exception, so a caller
    cannot mistake a blocked claim for a missing one.
    """
    ov = check_overlap(x_query, X_ref, treated, target_treatment)
    ov_d = {
        "in_support": ov.in_support, "query_propensity": ov.propensity,
        "support_range": [ov.support_low, ov.support_high],
        "n_reference_treated": ov.n_reference, "reason": ov.reason,
    }
    if not ov.in_support:
        return CounterfactualOutput(False, f"POSITIVITY VIOLATION: {ov.reason}", None, ov_d, {})

    ps = estimate_propensity(X_ref, treated)
    sens = marginal_sensitivity_tipping_point(y, treated, ps, seed=seed)
    g = sens["gamma_star"]
    if g is not None and g <= GAMMA_MIN_FOR_CLAIM:
        return CounterfactualOutput(
            False,
            f"CONFOUNDING FRAGILITY: tipping point Gamma* = {g:.2f} is at or below the "
            f"{GAMMA_MIN_FOR_CLAIM} minimum, so an unmeasured confounder shifting treatment odds "
            f"by {100*(g-1):.0f}% would already overturn the effect",
            None, ov_d, sens,
        )

    w1 = treated / np.clip(ps, 1e-3, None)
    w0 = (1 - treated) / np.clip(1 - ps, 1e-3, None)
    effect = float(np.sum(w1 * y) / max(np.sum(w1), 1e-9) - np.sum(w0 * y) / max(np.sum(w0), 1e-9))
    return CounterfactualOutput(True, "", effect, ov_d, sens)


# --------------------------------------------------------------------------------------
# H4.2: support-aware policy stability
# --------------------------------------------------------------------------------------

def reference_bandwidth(states: np.ndarray, sample: int = 2000, seed: int = 4201) -> float:
    """Kernel bandwidth from the reference data's own nearest-neighbour scale.

    Set from the median nearest-neighbour distance among behaviour states, so the kernel is
    calibrated to how densely the behaviour policy actually covers the space rather than to an
    arbitrary constant.
    """
    sd = np.std(states, axis=0)
    sd[sd < 1e-9] = 1.0
    Z = states / sd
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
    sub = Z[idx]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(max(np.median(np.min(d, axis=1)), 1e-6))


def behaviour_support(states: np.ndarray, actions: np.ndarray, query: np.ndarray,
                      n_actions: int, bandwidth: float | None = None) -> tuple[np.ndarray, float]:
    """Kernel estimate of the behaviour action distribution at a state, with its ESS.

    The ESS is computed from FIXED-BANDWIDTH Gaussian weights over the whole reference set, not
    from the k nearest neighbours. That distinction matters and an earlier k-nearest version of
    this function got it wrong: with a fixed k, the weights 1/(1+d) are all of similar size
    whether the neighbours are close or distant, so sum(w)^2 / sum(w^2) returns approximately k
    everywhere and every state reads as well supported. It measured how uniform the weights were,
    not how much data was nearby. With a fixed bandwidth the weights of distant points decay
    towards zero, so a state in a sparse region genuinely yields a small ESS, which is the
    quantity the abstention rule needs.
    """
    sd = np.std(states, axis=0)
    sd[sd < 1e-9] = 1.0
    h = reference_bandwidth(states) if bandwidth is None else bandwidth
    d = np.linalg.norm((states - query) / sd, axis=1)
    w = np.exp(-0.5 * (d / h) ** 2)
    sw = float(np.sum(w))
    if sw <= 1e-12:
        return np.full(n_actions, 1.0 / n_actions), 0.0
    ess = float(sw ** 2 / max(float(np.sum(w ** 2)), 1e-12))
    dist = np.zeros(n_actions)
    np.add.at(dist, np.clip(actions.astype(int), 0, n_actions - 1), w)
    tot = dist.sum()
    return (dist / tot if tot > 0 else np.full(n_actions, 1.0 / n_actions)), ess


def support_aware_action(agent: Any, state: np.ndarray, states: np.ndarray, actions: np.ndarray,
                         n_actions: int, ess_threshold: float = SUPPORT_ESS_THRESHOLD,
                         min_action_support: float = 0.05) -> dict[str, Any]:
    """Greedy action restricted to behaviour-supported actions, or an explicit abstention."""
    dist, ess = behaviour_support(states, actions, state, n_actions)
    if ess < ess_threshold:
        return {"abstained": True, "action": None, "ess": ess,
                "reason": f"ESS {ess:.2f} below threshold {ess_threshold}"}
    allowed = np.where(dist >= min_action_support)[0]
    if len(allowed) == 0:
        return {"abstained": True, "action": None, "ess": ess,
                "reason": "no action reaches the minimum behaviour support at this state"}
    import torch
    with torch.no_grad():
        q = agent.q(torch.tensor(state, dtype=torch.float32)[None])[0].numpy()
    masked = np.full(n_actions, -np.inf)
    masked[allowed] = q[allowed]
    return {"abstained": False, "action": int(np.argmax(masked)), "ess": ess,
            "n_allowed_actions": int(len(allowed)), "reason": ""}


def run_h4_2_policy_stability(
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    n_train: int = 120,
    steps: int = 3500,
    eval_seed: int = 142,
    n_eval_states: int = 1200,
    variant: str = "observable",
    v0: float = 40.0,
    alpha_cql: float = 1.0,
    gamma: float = 0.97,
) -> dict[str, Any]:
    """Cross-seed action disagreement, measured where the behaviour data can settle it.

    Support is estimated on ONE fixed reference dataset rather than each seed's own training data,
    so whether a state is well-supported is a property of the behaviour distribution and not of the
    seed under test. Otherwise each agent would be judged on a different set of states and the
    disagreement rates would not be comparable.

    Both numbers are reported: the all-states rate, directly comparable to the v2.4 anchor of
    0.855, and the supported-states rate that H4.2's criterion is written against. The abstention
    rate is reported with them, because a policy that abstains almost everywhere would agree with
    itself trivially and that must be visible.
    """
    import numpy as _np
    from athena_rl import ACTIONS, CQLAgent, build_simulator_dataset

    n_actions = len(ACTIONS)

    # Fixed reference behaviour data: defines support, and supplies the evaluation states.
    ref = build_simulator_dataset(n_patients=n_train, variant=variant, seed=eval_seed, v0=v0)
    ref_s, ref_a = ref["s"], ref["a"]

    rng = _np.random.default_rng(eval_seed)
    pick = rng.choice(len(ref_s), size=min(n_eval_states, len(ref_s)), replace=False)
    eval_states = ref_s[pick]

    agents = []
    for sd in seeds:
        ds = build_simulator_dataset(n_patients=n_train, variant=variant, seed=sd, v0=v0)
        agents.append(
            CQLAgent(variant, alpha_cql=alpha_cql, gamma=gamma).fit(ds, steps=steps, seed=sd)
        )

    # Support is seed-independent, so compute it once per evaluation state.
    h = reference_bandwidth(ref_s)
    support = [behaviour_support(ref_s, ref_a, s, n_actions, bandwidth=h) for s in eval_states]
    ess = _np.array([e for _, e in support])
    supported = ess >= SUPPORT_ESS_THRESHOLD

    unmasked = _np.zeros((len(agents), len(eval_states)), dtype=int)
    masked = _np.full((len(agents), len(eval_states)), -1, dtype=int)
    for ai, ag in enumerate(agents):
        for si, st in enumerate(eval_states):
            unmasked[ai, si] = ag.act(st)
            dist, e = support[si]
            if e < SUPPORT_ESS_THRESHOLD:
                continue
            allowed = _np.where(dist >= 0.05)[0]
            if len(allowed) == 0:
                continue
            import torch
            with torch.no_grad():
                q = ag.q(torch.tensor(st, dtype=torch.float32)[None])[0].numpy()
            m = _np.full(n_actions, -_np.inf)
            m[allowed] = q[allowed]
            masked[ai, si] = int(_np.argmax(m))

    all_states_disagreement = float(_np.mean(_np.ptp(unmasked, axis=0) > 0))

    issued = _np.all(masked >= 0, axis=0)
    n_issued = int(issued.sum())
    supported_disagreement = (
        float(_np.mean(_np.ptp(masked[:, issued], axis=0) > 0)) if n_issued > 0 else float("nan")
    )

    # Adjacent-seed flips: H4.2's failure criterion names them specifically.
    adjacent = []
    for i in range(len(agents) - 1):
        pair = masked[[i, i + 1]][:, issued]
        adjacent.append(float(_np.mean(pair[0] != pair[1])) if n_issued > 0 else float("nan"))

    return {
        "stage": STAGE_H42,
        "hypothesis_id": HYPOTHESIS_H42,
        "variant": variant,
        "alpha_cql": alpha_cql,
        "gamma": gamma,
        "seeds": list(seeds),
        "n_eval_states": int(len(eval_states)),
        "ess_threshold": SUPPORT_ESS_THRESHOLD,
        "n_supported_states": int(supported.sum()),
        "n_states_with_action_issued": n_issued,
        "abstention_rate": float(1.0 - n_issued / max(len(eval_states), 1)),
        "ess_median": float(_np.median(ess)),
        "all_states_action_disagreement": all_states_disagreement,
        "cross_seed_supported_action_disagreement": supported_disagreement,
        "adjacent_seed_disagreements": adjacent,
        "max_adjacent_seed_disagreement": float(max(adjacent)) if adjacent else float("nan"),
        "v24_baseline_observable_disagreement": V24_CQL_OBSERVABLE_DISAGREEMENT,
        "registered_threshold": DISAGREEMENT_THRESHOLD,
        "criterion_met": bool(
            n_issued > 0 and supported_disagreement < DISAGREEMENT_THRESHOLD
        ),
        "provenance_origins": ["SIMULATED_MECHANISTIC", "SIMULATOR_TRAINED"],
    }
