"""ATHENA Phase 6.4 (P6-410, P6-413..P6-417): Multi-Seed Uncertainty, Misspecification & Non-Degenerate Policy Gate."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from athena_contracts import OPEEvaluationReport, ProvenanceOrigin
from athena_rl import ACTIONS, CQLAgent, rollout
from athena_rl.conservative_policy import (
    SupportConstrainedEnsemblePolicy,
    SupportConstrainedPolicy,
    compute_action_diagnostics,
)
from athena_rl.offline_evaluation import (
    build_support_logged_episodes,
    evaluate_fqe_and_doubly_robust_ope,
    evaluate_importance_sampling,
    evaluate_subgroup_ess,
)
from athena_rl.support import audit_state_action_support
from athena_simulation import sample_prior_params


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_p6_offline_policy_evaluation(
    *,
    n_train_patients: int = 40,
    n_eval_patients: int = 30,
    seeds: tuple[int, ...] = (6401, 6402, 6403),
    cql_steps: int = 600,
    alpha_cql: float = 0.5,
) -> tuple[OPEEvaluationReport, dict[str, Any]]:
    """Run full P6.4 support-constrained OPE, multi-seed stability & simulator misspecification audit (P6-401..P6-417).

    Evaluates strictly against pre-registered non-degenerate criteria. If any criterion fails,
    `passed_non_degenerate_criteria = False` and `POLICY_EVALUATION_VALIDATED` remains LOCKED.
    """
    ds = build_support_logged_episodes(n_patients=n_train_patients, variant="observable", seed=seeds[0])
    cov_summary = audit_state_action_support(ds["s"], ds["a"], n_actions=len(ACTIONS))

    # Train support-constrained policies across multiple seeds (P6-414)
    policies: list[SupportConstrainedPolicy] = []
    for sd in seeds:
        ag = CQLAgent("observable", alpha_cql=alpha_cql).fit(ds, steps=cql_steps, seed=sd)
        policies.append(SupportConstrainedPolicy(ag, ds["s"], ds["a"]))

    primary = policies[0]

    # 1. Offline Policy Evaluation: IS, WIS, DR-OPE, subgroup ESS, and terminal-consistent FQE (P6-405..P6-409)
    is_wis = evaluate_importance_sampling(ds["episodes"], primary.action_probs)
    subgroup_ess = evaluate_subgroup_ess(ds["episodes"], primary.action_probs)
    fqe_dr = evaluate_fqe_and_doubly_robust_ope(ds, primary, primary.action_probs, fqe_steps=500, seed=seeds[0] + 10)
    lcb_ensemble = SupportConstrainedEnsemblePolicy(policies)

    # 2. Held-out patient-level Monte Carlo comparison vs CONST_0.25 and OBSERVATION (P6-410, P6-413)
    rng_eval = np.random.default_rng(seeds[0] + 999)
    eval_params = [sample_prior_params(rng_eval, 40.0) for _ in range(n_eval_patients)]

    pol_rets, comp_rets, obs_rets = [], [], []
    chosen_actions: list[int] = []
    n_abstained = 0
    n_queries = 0

    def _primary_choose(s_vec: np.ndarray, _obs: dict[str, float]) -> int:
        nonlocal n_abstained, n_queries
        n_queries += 1
        a, abst, _ = primary.act_with_abstention(s_vec)
        if abst:
            n_abstained += 1
            act = primary.act(s_vec)
        else:
            act = a
        chosen_actions.append(act)
        return act

    for p in eval_params:
        pol_rets.append(rollout(40.0, p, _primary_choose, "observable").ret)
        comp_rets.append(rollout(40.0, p, lambda _s, _o: 1, "observable").ret)  # CONST_0.25
        obs_rets.append(rollout(40.0, p, lambda _s, _o: 0, "observable").ret)  # OBSERVATION

    pol_arr = np.asarray(pol_rets, dtype=float)
    comp_arr = np.asarray(comp_rets, dtype=float)
    diffs = pol_arr - comp_arr

    # Patient-level paired bootstrap 95% CI (P6-410)
    rng_b = np.random.default_rng(seeds[0] + 55)
    b_means = [float(np.mean(diffs[rng_b.integers(0, len(diffs), size=len(diffs))])) for _ in range(400)]
    ci_lo, ci_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))

    # 3. Cross-seed action disagreement on supported probe states (P6-414)
    probe_idx = rng_b.choice(len(ds["s"]), size=min(200, len(ds["s"])), replace=False)
    disagree_cnt = 0
    supported_cnt = 0
    for idx in probe_idx:
        st = ds["s"][idx]
        acts_seeds = [pol.act_with_abstention(st) for pol in policies]
        if any(x[1] for x in acts_seeds):
            continue
        supported_cnt += 1
        if len({x[0] for x in acts_seeds}) > 1:
            disagree_cnt += 1
    disagreement = float(disagree_cnt / max(supported_cnt, 1))

    # 4. Simulator misspecification stress test: 1.35x faster resistant clone growth (P6-415)
    misspec_params = [p.model_copy(update={"r_R": p.r_R * 1.35}) for p in eval_params]
    mis_pol = np.mean([rollout(40.0, p, lambda s, _o: primary.act(s), "observable").ret for p in misspec_params])
    mis_comp = np.mean([rollout(40.0, p, lambda _s, _o: 1, "observable").ret for p in misspec_params])
    misspec_delta = float(mis_pol - mis_comp)

    # 5. Non-degenerate policy acceptance criteria check (P6-417)
    act_diag = compute_action_diagnostics(chosen_actions)
    abst_rate = float(n_abstained / max(n_queries, 1))
    delta_mean = float(np.mean(diffs))

    blockers: list[str] = []
    if act_diag["action_entropy"] < 0.45:
        blockers.append(f"DEGENERATE_COLLAPSE: action_entropy={act_diag['action_entropy']:.3f} < 0.45 nats.")
    if abst_rate > 0.35:
        blockers.append(f"EXCESSIVE_ABSTENTION: abstention_rate={abst_rate:.3f} > 0.35.")
    if ci_lo < -0.50:
        blockers.append(f"INFERIOR_TO_CONST_0.25: paired delta 95% CI [{ci_lo:.2f}, {ci_hi:.2f}] fails non-inferiority (>= -0.50).")
    if disagreement > 0.25:
        blockers.append(f"CROSS_SEED_INSTABILITY: disagreement={disagreement:.3f} > 0.25 across {len(seeds)} seeds.")

    report = OPEEvaluationReport(
        report_id="OPE-P6.4-SUPPORT-CONSTRAINED-CQL",
        policy_name="SupportConstrainedCQL(observable)",
        comparator_name="CONST_0.25",
        origin=ProvenanceOrigin.SIMULATOR_TRAINED,
        n_trajectories=len(ds["episodes"]),
        state_action_coverage_rate=cov_summary["state_action_coverage_rate"],
        abstention_rate=round(abst_rate, 4),
        action_distribution=act_diag["action_distribution"],
        action_entropy=act_diag["action_entropy"],
        effective_sample_size=is_wis["effective_sample_size"],
        is_estimate=is_wis["is_estimate"],
        wis_estimate=is_wis["wis_estimate"] if np.isfinite(is_wis["wis_estimate"]) else None,
        dr_ope_estimate=fqe_dr["dr_ope_estimate"],
        fqe_estimate=fqe_dr["fqe_estimate"],
        monte_carlo_true_return=round(float(np.mean(pol_arr)), 4),
        comparator_return=round(float(np.mean(comp_arr)), 4),
        delta_vs_comparator=round(delta_mean, 4),
        delta_ci_low=round(ci_lo, 4),
        delta_ci_high=round(ci_hi, 4),
        cross_seed_disagreement=round(disagreement, 4),
        misspecification_delta=round(misspec_delta, 4),
        passed_non_degenerate_criteria=len(blockers) == 0,
        blocking_reasons=blockers,
        created_at_utc=_utc_now(),
    )

    ens_rets = [rollout(40.0, p, lambda s, _o: lcb_ensemble.act(s), "observable").ret for p in eval_params]
    all_const_returns = {
        f"CONST_{ACTIONS[idx]:.2f}": round(
            float(np.mean([rollout(40.0, p, lambda _s, _o, i=idx: i, "observable").ret for p in eval_params])),
            4,
        )
        for idx in range(len(ACTIONS))
    }

    detail = {
        "support_coverage": cov_summary,
        "subgroup_ess": subgroup_ess,
        "lcb_ensemble_return": round(float(np.mean(ens_rets)), 4),
        "all_constant_dose_comparators": all_const_returns,
        "observation_baseline_return": round(float(np.mean(obs_rets)), 4),
        "misspecification_policy_return": round(float(mis_pol), 4),
        "misspecification_comparator_return": round(float(mis_comp), 4),
        "policy_gate_status": (
            "REMAINS_LOCKED_SCIENTIFIC_FAILURE"
            if blockers
            else "SIMULATOR_CRITERIA_MET_CLINICAL_LOCK_PRESERVED"
        ),
    }
    return report, detail
