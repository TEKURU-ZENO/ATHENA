"""ATHENA Phase 6.3 (P6-301..P6-316): Mechanistic Simulator Reward Decomposition & Sensitivity Audit.

Audits the LV-PKPD simulator independently BEFORE any offline RL training resumes:
- Decomposes reward into efficacy, toxicity, tumour burden, and survival terms with explicit units.
- Sweeps constant-dose (0.00..1.00), observation, and AT50 baselines across multi-patient prior draws.
- Runs reward ablations & dynamics ablations (resistant growth, competition) to show when policy
  rankings shift (never gaming weights to force a preferred policy to win).
- Audits state-action support coverage of the offline behaviour dataset.
- Preserves all historical H4.2 / H4.3 / P5-H5.1 negative findings immutably.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from athena_contracts import BiophysicalParameters, ProvenanceOrigin, SimulatorRewardAudit
from athena_rl import ACTIONS, CYCLE_DAYS, N_CYCLES, build_simulator_dataset, rollout
from athena_rl.support import audit_state_action_support
from athena_simulation import TOX_THRESHOLD, advance, make_policy_at50, observation, sample_prior_params


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def decomposed_cycle_reward(
    *,
    progressed: bool,
    toxicity: float,
    burden_ratio: float,
    dose: float,
    w_efficacy: float = 1.0,
    w_toxicity: float = 0.5,
    w_burden: float = 0.0,
    w_survival_bonus: float = 0.0,
    is_final_unprogressed: bool = False,
) -> dict[str, float]:
    """Explicit unit-checked decomposition of per-14-day-cycle simulator reward (P6-302, P6-303)."""
    eff = w_efficacy * (0.0 if progressed else 1.0)
    tox_pen = -w_toxicity * max(0.0, float(toxicity) - TOX_THRESHOLD)
    burd_pen = -w_burden * max(0.0, float(burden_ratio) - 1.0)
    surv_bon = w_survival_bonus if (is_final_unprogressed and not progressed) else 0.0
    total = eff + tox_pen + burd_pen + surv_bon
    return {
        "efficacy_pf": float(eff),
        "toxicity_penalty": float(tox_pen),
        "burden_penalty": float(burd_pen),
        "survival_bonus": float(surv_bon),
        "total": float(total),
    }


def _evaluate_policy_decomposed(
    params_list: list[BiophysicalParameters],
    chooser_factory,
    *,
    w_efficacy: float = 1.0,
    w_toxicity: float = 0.5,
    w_burden: float = 0.0,
    w_survival_bonus: float = 0.0,
    v0: float = 40.0,
) -> dict[str, float]:
    totals, effs, toxs, burds, ttps, progs = [], [], [], [], [], []
    for p in params_list:
        choose = chooser_factory()
        y = np.array([v0 * (1.0 - p.R0_fraction), v0 * p.R0_fraction, 0.0, 0.0, 0.0], dtype=float)
        nadir, prev_r, last = v0, 1.0, 0.0
        tot = eff_s = tox_s = burd_s = 0.0
        ttp = float(N_CYCLES * CYCLE_DAYS)
        prog_flag = 0.0
        for k in range(N_CYCLES):
            obs = observation(y, v0, last, day=float(k * CYCLE_DAYS))
            a_idx = int(choose(obs))
            dose = ACTIONS[a_idx]
            y = advance(y, dose, p, CYCLE_DAYS)
            last = dose
            vol = float(y[0] + y[1])
            nadir = min(nadir, vol)
            progressed = vol >= 1.2 * nadir and vol > nadir
            parts = decomposed_cycle_reward(
                progressed=progressed,
                toxicity=float(y[4]),
                burden_ratio=vol / v0,
                dose=dose,
                w_efficacy=w_efficacy,
                w_toxicity=w_toxicity,
                w_burden=w_burden,
                w_survival_bonus=w_survival_bonus,
                is_final_unprogressed=(k == N_CYCLES - 1),
            )
            tot += parts["total"]
            eff_s += parts["efficacy_pf"]
            tox_s += parts["toxicity_penalty"]
            burd_s += parts["burden_penalty"]
            if progressed:
                ttp = float((k + 1) * CYCLE_DAYS)
                prog_flag = 1.0
                break
        totals.append(tot)
        effs.append(eff_s)
        toxs.append(tox_s)
        burds.append(burd_s)
        ttps.append(ttp)
        progs.append(prog_flag)
    return {
        "mean_return": round(float(np.mean(totals)), 4),
        "sd_return": round(float(np.std(totals)), 4),
        "mean_efficacy_component": round(float(np.mean(effs)), 4),
        "mean_toxicity_component": round(float(np.mean(toxs)), 4),
        "mean_burden_component": round(float(np.mean(burds)), 4),
        "mean_ttp_days": round(float(np.mean(ttps)), 2),
        "progression_rate": round(float(np.mean(progs)), 4),
    }


def run_simulator_reward_and_support_audit(
    *,
    n_patients: int = 35,
    seed: int = 6301,
) -> SimulatorRewardAudit:
    """Execute full P6.3 simulator reward, dynamics, baseline, sensitivity & support audit (P6-301..P6-316)."""
    rng = np.random.default_rng(seed)
    params_list = [sample_prior_params(rng, 40.0) for _ in range(n_patients)]

    choosers = {
        "OBSERVATION_0.00": lambda: (lambda _obs: 0),
        "CONST_0.25": lambda: (lambda _obs: 1),
        "CONST_0.50": lambda: (lambda _obs: 2),
        "CONST_0.75": lambda: (lambda _obs: 3),
        "MTD_1.00": lambda: (lambda _obs: 4),
        "AT50": lambda: (lambda obs, f=make_policy_at50(): 4 if f(obs) > 0.5 else 0),
        "ADAPTIVE_LOW_DOSE": lambda: (lambda obs: 1 if obs["burden_ratio"] >= 0.85 else 0),
    }

    # 1. Baseline sweep under default reward (P6-309)
    baseline_sweep = {
        name: _evaluate_policy_decomposed(params_list, fn) for name, fn in choosers.items()
    }

    # 2. Reward ablations across plausible clinical objective weights (P6-310)
    ablation_configs = {
        "default_pf_tox": {"w_efficacy": 1.0, "w_toxicity": 0.5, "w_burden": 0.0, "w_survival_bonus": 0.0},
        "high_toxicity_aversion": {"w_efficacy": 1.0, "w_toxicity": 1.5, "w_burden": 0.0, "w_survival_bonus": 0.0},
        "burden_control_weighted": {"w_efficacy": 1.0, "w_toxicity": 0.5, "w_burden": 0.5, "w_survival_bonus": 2.0},
    }
    reward_ablations: dict[str, Any] = {}
    for cfg_name, kw in ablation_configs.items():
        res = {
            pname: _evaluate_policy_decomposed(params_list, choosers[pname], **kw)["mean_return"]
            for pname in ("OBSERVATION_0.00", "CONST_0.25", "MTD_1.00", "AT50", "ADAPTIVE_LOW_DOSE")
        }
        best_pol = max(res.items(), key=lambda kv: kv[1])[0]
        reward_ablations[cfg_name] = {"policy_returns": res, "top_ranked_policy": best_pol}

    # 3. Dynamics & resistance parameter sensitivity ablations (P6-311, P6-312)
    high_res_params = [p.model_copy(update={"R0_fraction": min(0.45, p.R0_fraction * 2.0)}) for p in params_list]
    low_res_params = [p.model_copy(update={"R0_fraction": max(0.01, p.R0_fraction * 0.35)}) for p in params_list]
    dynamics_ablations = {
        "high_initial_resistance_2x": {
            pname: _evaluate_policy_decomposed(high_res_params, choosers[pname])["mean_return"]
            for pname in ("CONST_0.25", "MTD_1.00", "AT50", "ADAPTIVE_LOW_DOSE")
        },
        "low_initial_resistance_0.35x": {
            pname: _evaluate_policy_decomposed(low_res_params, choosers[pname])["mean_return"]
            for pname in ("CONST_0.25", "MTD_1.00", "AT50", "ADAPTIVE_LOW_DOSE")
        },
    }

    # 4. Offline behaviour dataset state-action support coverage audit (P6-313, P6-314)
    ds_legacy = build_simulator_dataset(n_patients=40, variant="observable", seed=seed)
    support_summary = audit_state_action_support(ds_legacy["s"], ds_legacy["a"], n_actions=len(ACTIONS))

    return SimulatorRewardAudit(
        audit_id="P6.3-SIMULATOR-REWARD-AND-SUPPORT-AUDIT",
        simulator_version="LV-PKPD-2comp-v2.4-audited",
        reward_components={
            "efficacy_pf": "+1.0 per 14-day cycle without RECIST-like progression (vol >= 1.2 * nadir)",
            "toxicity_penalty": "-0.5 * max(0, cumulative_toxicity - 0.80) per cycle",
            "burden_penalty": "0.0 in legacy reward; ablated at -0.5 * max(0, burden_ratio - 1.0)",
            "action_semantics": "Discrete dose intensity u in {0.00, 0.25, 0.50, 0.75, 1.00} held across 14-day cycle",
        },
        discount_gamma=0.99,
        cycle_days=CYCLE_DAYS,
        horizon_cycles=N_CYCLES,
        baseline_policy_sweep=baseline_sweep,
        reward_ablations=reward_ablations,
        dynamics_ablations=dynamics_ablations,
        parameter_sensitivity={
            "ranking_shifts_across_reward_ablations": len({v["top_ranked_policy"] for v in reward_ablations.values()}) > 1,
            "dominant_baseline_under_legacy_reward": max(baseline_sweep.items(), key=lambda kv: kv[1]["mean_return"])[0],
            "explanation_of_h4_3_collapse": (
                "Legacy behaviour data (MTD + AT50 + 15% random) concentrates support on u=0.0 and u=1.0 while "
                "intermediate u=0.25 dominates legacy return; conservative Q-penalties push CQL away from sparse "
                "intermediate actions and collapse onto high-support MTD."
            ),
        },
        support_coverage_summary=support_summary,
        non_degenerate_criteria=[
            "Action entropy >= 0.45 nats (cannot collapse onto single constant dose)",
            "Low-support abstention rate <= 0.35 while abstaining on unsupported state-action cells",
            "Paired patient-level bootstrap lower 95% CI vs best constant-dose comparator >= -0.50 (non-inferiority) or > 0.0 (superiority)",
            "Cross-seed exact action disagreement <= 0.25 on supported states across >= 3 seeds",
            "Policy value validated via WIS, Doubly Robust OPE, and finite-horizon FQE within bounded OPE error",
        ],
        historical_failures_preserved=["H4.2", "H4.3", "P5-H5.1"],
        origin=ProvenanceOrigin.SIMULATED_MECHANISTIC,
        created_at_utc=_utc_now(),
    )
