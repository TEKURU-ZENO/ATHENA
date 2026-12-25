"""Stage 3.2B (P3-106): run the H2.3 multi-state disease-response transition experiment.

Protocol, fixed before fitting:
  * Patient-disjoint 70/30 split, seeded. A patient's whole trajectory sits on one side.
  * The 30% held-out side is split again 50/50 into conformal calibration and conformal test.
  * Transition rates are fitted on the 70% only. Nothing is tuned on held-out data.
  * Every registered criterion is evaluated once.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from athena_longitudinal import (  # noqa: E402
    ARTIFACTS,
    HYPOTHESIS_ID,
    MIN_TRANSITION_SUPPORT,
    NOMINAL_COVERAGE,
    RAW,
    SPLIT_SEED,
    STAGE,
    STATES,
    conformal_prediction_sets,
    evaluate_forecast,
    fit_ctmc,
    load_trajectories,
    patient_split,
    sha256_file,
    transition_counts,
)
from athena_registry import prepare_registered_run, save_run_manifest  # noqa: E402


def main() -> int:
    t0 = time.time()
    print(f"[H2.3] {STAGE}: multi-state disease-response transitions", flush=True)

    spec, manifest = prepare_registered_run(
        HYPOTHESIS_ID,
        notes=STAGE,
        provenance_origins=["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
        tuning_datasets=["GDC-LONGITUDINAL-FOLLOWUPS"],
        evaluation_datasets=["GDC-LONGITUDINAL-HELDOUT"],
        verify_hashes=False,
    )
    print(f"[H2.3] registered run prepared; status {spec.status}", flush=True)

    trajs = load_trajectories()
    train, held = patient_split(trajs, test_fraction=0.3, seed=SPLIT_SEED)
    calib, conf_test = patient_split(held, test_fraction=0.5, seed=777)

    train_keys = {t.patient_key for t in train}
    held_keys = {t.patient_key for t in held}
    assert not (train_keys & held_keys), "patient leakage between fit and held-out partitions"

    print(f"[H2.3] {len(trajs)} trajectories | fit {len(train)} | held-out {len(held)} "
          f"(calib {len(calib)} / conformal-test {len(conf_test)})", flush=True)

    counts_all = transition_counts(trajs)
    fit = fit_ctmc(train)
    print(f"[H2.3] fit converged={fit.converged} free_rates={fit.n_parameters} "
          f"nll={fit.neg_log_likelihood:.2f}", flush=True)

    rates = fit.rate_report()
    forecast = evaluate_forecast(fit, held)
    conformal = conformal_prediction_sets(fit, calib, conf_test, nominal=NOMINAL_COVERAGE)

    c1 = forecast["heldout_next_state_logloss_ratio_vs_persistence"]
    c2 = conformal["conformal_coverage_abs_error"]
    c3 = rates["unidentifiable_transition_point_estimates"]

    gate = {
        "heldout_next_state_logloss_ratio_vs_persistence": c1,
        "criterion_1_lt_1_0": bool(c1 < 1.0),
        "conformal_coverage_abs_error": c2,
        "criterion_2_le_0_05": bool(c2 <= 0.05),
        "unidentifiable_transition_point_estimates": c3,
        "criterion_3_eq_0": bool(c3 == 0),
    }
    gate["verdict"] = "PASSED" if all(
        gate[k] for k in ("criterion_1_lt_1_0", "criterion_2_le_0_05", "criterion_3_eq_0")
    ) else "FAILED"

    report = {
        "stage": STAGE,
        "hypothesis_id": HYPOTHESIS_ID,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_provenance": {
            "followups_sha256": sha256_file(RAW / "gdc_longitudinal_followups.json"),
            "origin": "OBSERVED_EXTERNAL",
            "note": (
                "Real observed clinical follow-up records. No simulated or synthetic trajectory "
                "contributes to any number in this report."
            ),
        },
        "design": {
            "state_space": list(STATES),
            "state_space_note": (
                "Clinician-recorded response categories plus death as an absorbing state. These "
                "carry NO kinetic interpretation: no growth rate, no tumour volume, no burden."
            ),
            "model": "continuous-time Markov chain, transition probabilities expm(Q*dt)",
            "why_continuous_time": (
                "Observed follow-up spacing runs 3 to 1603 days (median 361). A discrete-step "
                "model would treat a 3-day and a 4-year gap as the same step and misstate rates."
            ),
            "n_trajectories": len(trajs),
            "n_fit_patients": len(train),
            "n_heldout_patients": len(held),
            "split_seed": SPLIT_SEED,
            "patient_disjoint": True,
            "missing_handling": (
                "disease_response values of Unknown and Not Reported are dropped as missing and "
                "are never recoded as an observed clinical state."
            ),
        },
        "observed_transition_counts": {
            f"{a}->{b}": int(counts_all[i, j])
            for i, a in enumerate(STATES) for j, b in enumerate(STATES) if i != j
        },
        "transition_rates": rates,
        "heldout_forecast": forecast,
        "conformal_calibration": conformal,
        "h2_3_acceptance_gate_evaluation": gate,
        "interpretation_caveat": (
            "This model forecasts transitions between observed response categories. It does not "
            "estimate tumour growth kinetics and does not supersede H2.1's mechanistic question, "
            "which remains unanswerable because no ATHENA-accessible cohort records continuous "
            "tumour burden. Rates are reported only where both the observation count and the "
            "width of the 95% interval support a number; all others are listed as unidentified."
        ),
    }

    out = ARTIFACTS / "h2_3_longitudinal_report.json"
    out.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")

    save_run_manifest(
        manifest,
        metrics={
            "heldout_next_state_logloss_ratio_vs_persistence": float(c1),
            "conformal_coverage_abs_error": float(c2),
            "unidentifiable_transition_point_estimates": int(c3),
            "empirical_coverage": float(conformal["empirical_coverage"]),
        },
        status="COMPLETED",
        output_dir=ARTIFACTS / "run_manifests",
    )

    print("\n=== H2.3 ACCEPTANCE GATE ===", flush=True)
    print(f"  C1 held-out log-loss ratio vs persistence : {c1:.4f}  (< 1.00)  "
          f"{'PASS' if gate['criterion_1_lt_1_0'] else 'FAIL'}")
    print(f"     model NLL {forecast['model_mean_neg_log_likelihood']:.4f} vs persistence "
          f"{forecast['persistence_mean_neg_log_likelihood']:.4f} on "
          f"{forecast['n_heldout_transitions']} held-out transitions")
    print(f"  C2 conformal coverage error               : {c2:.4f}  (<= 0.05) "
          f"{'PASS' if gate['criterion_2_le_0_05'] else 'FAIL'}")
    print(f"     empirical {conformal['empirical_coverage']:.4f} vs nominal {NOMINAL_COVERAGE}, "
          f"mean set size {conformal['mean_set_size']:.2f}")
    print(f"  C3 unidentifiable point estimates         : {c3}       (== 0)   "
          f"{'PASS' if gate['criterion_3_eq_0'] else 'FAIL'}")
    print(f"     {rates['n_identified']} rates reported with intervals, "
          f"{rates['n_unidentified']} refused as unidentified")
    print(f"\n  VERDICT: {gate['verdict']}")
    print(f"\n[H2.3] wrote {out.name} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
