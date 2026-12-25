"""Run the WS4 hypotheses: positivity-gated counterfactuals (H4.1) and policy stability (H4.2/H4.3).

Usage:
    python scripts/run_h4_causal.py H4.1
    python scripts/run_h4_causal.py H4.2
    python scripts/run_h4_causal.py H4.3
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from athena_causal import (  # noqa: E402
    DISAGREEMENT_THRESHOLD,
    GAMMA_MIN_FOR_CLAIM,
    HYPOTHESIS_H41,
    STAGE_H41,
    issue_counterfactual,
    run_h4_2_policy_stability,
)
from athena_registry import prepare_registered_run, save_run_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

BEST_CONSTANT_DOSE = 0.25
BEST_CONSTANT_DOSE_RETURN = 19.45


def _simulated_treatment_cohort(n: int = 500, seed: int = 4101):
    """A confounded treatment cohort derived from the LV-PKPD simulator's own prior.

    Treatment assignment depends on observed baseline burden and resistant fraction, so the
    resulting cohort has genuine confounding structure rather than a randomised one: without
    adjustment the naive difference is biased, which is what makes the diagnostics meaningful.
    """
    from athena_simulation import named_policy, sample_prior_params, simulate

    rng = np.random.default_rng(seed)
    rows, treated, outcome = [], [], []
    for _ in range(n):
        p = sample_prior_params(rng, 40.0)
        x = np.array([p.r_S, p.R0_fraction, p.E_max])
        # Sicker-looking patients are more likely to be treated aggressively.
        logit = 3.0 * (p.R0_fraction - 0.1) + 2.0 * (p.r_S - 0.02) * 50.0
        t = int(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
        sim = simulate(40.0, p, named_policy("MTD" if t else "observation"), 364)
        traj = sim["trajectory"]
        final = float(traj[-1][1][0] + traj[-1][1][1])
        rows.append(x)
        treated.append(t)
        outcome.append(-np.log(max(final, 1e-9)))  # higher is better: lower final burden
    return np.asarray(rows), np.asarray(treated), np.asarray(outcome)


def run_h4_1() -> dict:
    _spec, manifest = prepare_registered_run(
        HYPOTHESIS_H41,
        notes=STAGE_H41,
        provenance_origins=["PRIOR_HEURISTIC", "INFERRED_MECHANISTIC", "SIMULATED_MECHANISTIC"],
        tuning_datasets=["LV-PKPD-SIMULATOR"],
        evaluation_datasets=["LV-PKPD-SIMULATOR"],
        verify_hashes=False,
    )
    X, T, Y = _simulated_treatment_cohort()

    # A battery spanning in-support, far out-of-support, and boundary queries. The point is not
    # that all of them succeed -- it is that none of them can return an effect without both
    # diagnostics having passed first.
    queries = {
        "central_in_support": X.mean(axis=0),
        "mild_shift": X.mean(axis=0) + 0.5 * X.std(axis=0),
        "far_out_of_support_high": X.mean(axis=0) + 12.0 * X.std(axis=0),
        "far_out_of_support_low": X.mean(axis=0) - 12.0 * X.std(axis=0),
        "extreme_resistant": np.array([X[:, 0].mean(), 0.95, X[:, 2].mean()]),
    }

    results, violations = {}, 0
    for name, q in queries.items():
        out = issue_counterfactual(q, X, T, Y, target_treatment=1)
        # A violation is any issued effect whose gates did not both pass. This is the criterion.
        gates_ok = bool(out.overlap.get("in_support")) and (
            out.sensitivity.get("gamma_star") is None
            or out.sensitivity["gamma_star"] > GAMMA_MIN_FOR_CLAIM
        )
        if out.issued and not gates_ok:
            violations += 1
        if out.issued and out.effect is None:
            violations += 1
        results[name] = {
            "issued": out.issued, "effect": out.effect,
            "refusal_reason": out.refusal_reason,
            "overlap": out.overlap,
            "gamma_star": out.sensitivity.get("gamma_star"),
            "gates_both_passed": gates_ok,
        }

    n_refused = sum(1 for r in results.values() if not r["issued"])
    gate = {
        "positivity_violations_unblocked": violations,
        "criterion_met": bool(violations == 0),
        "n_queries": len(queries),
        "n_refused": n_refused,
        "gate_demonstrably_fires": bool(n_refused > 0),
        "note": (
            "Zero violations is achieved by construction: issue_counterfactual is the only path to "
            "an effect and computes both diagnostics before producing one. A by-construction "
            "guarantee is only meaningful if the gate actually refuses something, so the refusal "
            "count is reported alongside and must be non-zero for this result to mean anything."
        ),
    }
    verdict = "PASSED" if (violations == 0 and n_refused > 0) else "FAILED"
    report = {"stage": STAGE_H41, "hypothesis_id": HYPOTHESIS_H41, "run_id": manifest.run_id,
              "n_cohort": int(len(T)), "n_treated": int(T.sum()),
              "queries": results, "acceptance_gate": gate, "verdict": verdict}
    (ARTIFACTS / "h4_1_causal_gating_report.json").write_text(
        json.dumps(report, indent=2, default=float))
    save_run_manifest(manifest, metrics={"positivity_violations_unblocked": float(violations)},
                      status="COMPLETED", output_dir=ARTIFACTS / "run_manifests")
    print(json.dumps({"verdict": verdict, "gate": gate}, indent=2, default=float))
    return report


def run_policy(hypothesis_id: str) -> dict:
    """H4.2 as registered, or H4.3 with its non-degeneracy guards."""
    from athena_rl import evaluate_policies, rollout
    from athena_simulation import sample_prior_params

    stage = "3.4-P3-111" if hypothesis_id == "H4.2" else "3.4B-P3-112"
    _spec, manifest = prepare_registered_run(
        hypothesis_id, notes=stage,
        provenance_origins=["SIMULATED_MECHANISTIC", "SIMULATOR_TRAINED"],
        tuning_datasets=["LV-PKPD-SIMULATOR"], evaluation_datasets=["LV-PKPD-SIMULATOR"],
        verify_hashes=False,
    )

    # Constant-dose reference policies on the SAME held-out patients, so the comparison is paired.
    rp = np.random.default_rng(777)
    fixed = [sample_prior_params(rp, 40.0) for _ in range(40)]
    const = {}
    for di, dose in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        rets = [sum(rollout(40.0, p, lambda s, o, _d=di: _d, "observable").rewards) for p in fixed]
        const[str(dose)] = float(np.mean(rets))
    best_dose = max(const, key=const.get)
    best_return = const[best_dose]

    settings = [(1.0, 0.97), (5.0, 0.97), (20.0, 0.97)] if hypothesis_id == "H4.2" else \
               [(1.0, 0.97), (2.0, 0.97), (3.0, 0.97), (5.0, 0.97), (1.0, 0.995), (2.0, 0.995)]

    per_setting = []
    for alpha, gamma in settings:
        st = run_h4_2_policy_stability(seeds=(42, 43, 44, 45, 46), n_train=120, steps=3500,
                                       n_eval_states=600, alpha_cql=alpha, gamma=gamma)
        # Policy performance for this setting, on the same fixed patients.
        from athena_rl import CQLAgent, build_simulator_dataset
        rets = []
        for sd in (42, 43, 44):
            ds = build_simulator_dataset(n_patients=120, variant="observable", seed=sd)
            ag = CQLAgent("observable", alpha_cql=alpha, gamma=gamma).fit(ds, steps=3500, seed=sd)
            r = evaluate_policies({"observable": ag}, n_patients=40, seed=777, v0=40.0,
                                  fixed_params=fixed)["results"]["CQL[observable]"]
            rets.append(float(np.mean(r["returns"])))
        st.update({
            "alpha_cql": alpha, "gamma": gamma,
            "mean_return": float(np.mean(rets)),
            "mean_return_minus_best_constant_dose": float(np.mean(rets) - best_return),
        })
        per_setting.append(st)
        print(f"  alpha={alpha} gamma={gamma}: disagree="
              f"{st['cross_seed_supported_action_disagreement']:.4f} "
              f"return={st['mean_return']:.2f} (best constant {best_return:.2f}) "
              f"abstain={st['abstention_rate']:.3f}", flush=True)

    if hypothesis_id == "H4.2":
        ok = [s for s in per_setting
              if s["cross_seed_supported_action_disagreement"] < DISAGREEMENT_THRESHOLD]
        gate = {
            "cross_seed_supported_action_disagreement_best":
                min(s["cross_seed_supported_action_disagreement"] for s in per_setting),
            "criterion_met_numerically": bool(ok),
            "settings_meeting_criterion": [
                {"alpha_cql": s["alpha_cql"], "disagreement":
                 s["cross_seed_supported_action_disagreement"],
                 "mean_return": s["mean_return"],
                 "beats_best_constant_dose": s["mean_return"] > best_return} for s in ok],
            "any_meeting_setting_beats_best_constant_dose":
                any(s["mean_return"] > best_return for s in ok),
        }
        verdict = "DEGENERATE" if (ok and not gate["any_meeting_setting_beats_best_constant_dose"]) \
            else ("PASSED" if ok else "FAILED")
    else:
        passing = [
            s for s in per_setting
            if s["cross_seed_supported_action_disagreement"] < DISAGREEMENT_THRESHOLD
            and s["mean_return_minus_best_constant_dose"] > 0.0
            and s["abstention_rate"] <= 0.5
        ]
        gate = {
            "settings_satisfying_all_three_simultaneously": len(passing),
            "best_disagreement": min(s["cross_seed_supported_action_disagreement"]
                                     for s in per_setting),
            "best_return_margin": max(s["mean_return_minus_best_constant_dose"]
                                      for s in per_setting),
            "criterion_met": bool(passing),
        }
        verdict = "PASSED" if passing else "FAILED"

    report = {"stage": stage, "hypothesis_id": hypothesis_id, "run_id": manifest.run_id,
              "constant_dose_returns": const, "best_constant_dose": best_dose,
              "best_constant_dose_return": best_return,
              "per_setting": per_setting, "acceptance_gate": gate, "verdict": verdict}
    out = ARTIFACTS / f"{hypothesis_id.replace('.', '_').lower()}_policy_report.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    save_run_manifest(manifest, metrics={
        "cross_seed_supported_action_disagreement": float(gate.get("best_disagreement",
                                                                   gate.get("cross_seed_supported_action_disagreement_best", 0.0)))},
        status="COMPLETED", output_dir=ARTIFACTS / "run_manifests")
    print(json.dumps({"verdict": verdict, "gate": gate}, indent=2, default=float))
    return report


if __name__ == "__main__":
    hid = sys.argv[1] if len(sys.argv) > 1 else "H4.1"
    if hid == "H4.1":
        run_h4_1()
    else:
        run_policy(hid)
