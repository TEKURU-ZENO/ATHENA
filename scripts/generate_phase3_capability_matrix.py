"""Generate the machine-readable Phase 3 Scientific Capability Matrix (P4-001).

Reads committed Phase 3 artifacts, hypothesis configs, and capability gate definitions without
re-running any Phase 3 experiment, and writes `artifacts/phase3_capability_matrix.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_contracts import ProvenanceOrigin
from athena_data import load_raw_manifest_sha256
from athena_registry import (
    CONSUMED_PHASE3_REFERENCE_DATASETS,
    evaluate_capability_gates,
    evaluate_workstream_gates,
    load_hypothesis_registry,
)

ARTIFACTS = ROOT / "artifacts"
PHASE3_CLOSEOUT_TAG = "v3.0-phase3-closeout"
PHASE3_CLOSEOUT_COMMIT = "fa68b5b0083b4ffe2b76d922eb091f43a27718a7"


def _load_json(name: str) -> dict[str, Any]:
    path = ARTIFACTS / name
    return json.loads(path.read_text(encoding="utf-8"))


def build_phase3_capability_matrix() -> dict[str, Any]:
    ws_gates = evaluate_workstream_gates()
    cap_gates = evaluate_capability_gates()
    hyp_registry = load_hypothesis_registry()

    h1_1 = _load_json("h1_1_report.json")
    h1_2 = _load_json("h1_2_report.json")
    h1_3 = _load_json("h1_3_report.json")
    h2_2 = _load_json("h2_2_identifiability.json")
    h2_3 = _load_json("h2_3_longitudinal_report.json")
    h3_3 = _load_json("h3_3_transport_report.json")
    h4_1 = _load_json("h4_1_causal_gating_report.json")
    h4_2 = _load_json("h4_2_policy_report.json")
    h4_3 = _load_json("h4_3_policy_report.json")
    long_audit = _load_json("longitudinal_feasibility_audit.json")

    return {
        "artifact_id": "STAGE-4.0-P4-001-PHASE3-CAPABILITY-MATRIX",
        "baseline_release_tag": PHASE3_CLOSEOUT_TAG,
        "baseline_release_commit": PHASE3_CLOSEOUT_COMMIT,
        "raw_manifest_sha256": load_raw_manifest_sha256(),
        "immutable_provenance_origins": [o.value for o in ProvenanceOrigin],
        "global_ws5_unlocked": ws_gates["ws5_unlocked"],
        "global_ws5_gate_status": ws_gates["ws5_gate_status"],
        "blocking_phase3_gates": ws_gates["blocking_gates"],
        "consumed_phase3_reference_datasets": CONSUMED_PHASE3_REFERENCE_DATASETS,
        "phase3_hypothesis_summary": {
            hid: {
                "workstream": spec.workstream,
                "stage": spec.stage,
                "status": spec.status.value,
                "superseded_by": spec.superseded_by,
                "supersedes": spec.supersedes,
            }
            for hid, spec in sorted(hyp_registry.items())
        },
        "phase3_empirical_anchors": {
            "H1.1": {
                "verdict": h1_1["h1_1_acceptance_gate_evaluation"]["verdict"],
                "selected_arm_mean_cross_stain_c": h1_1["h1_1_acceptance_gate_evaluation"]["selected_arm_mean_cross_stain_c"],
                "mean_tss_variance_fraction": h1_1["h1_1_acceptance_gate_evaluation"]["mean_tss_variance_fraction"],
            },
            "H1.2": {
                "verdict": h1_2["h1_2_acceptance_gate_evaluation"]["verdict"],
                "locked_fold3_mpq": h1_2["h1_2_acceptance_gate_evaluation"]["primary_value"],
                "mean_aji": h1_2["h1_2_acceptance_gate_evaluation"]["secondary_mean_aji"],
            },
            "H1.3": {
                "verdict": (
                    "PASSED"
                    if h1_3["h1_3_phenotype_gate"]["multiclass_phenotype_pq_ge_threshold"]
                    else "FAILED"
                ),
                "locked_fold3_mpq": h1_3["h1_3_phenotype_gate"]["primary_value"],
                "registered_threshold": h1_3["h1_3_phenotype_gate"]["registered_threshold"],
                "mean_aji": h1_3["h1_3_phenotype_gate"]["secondary_mean_aji"],
            },
            "H2.1": {
                "status": long_audit["h2_1_status"],
                "total_usable_patients_found": long_audit["total_usable_patients_found"],
            },
            "H2.2": {
                "verdict": h2_2["verdict"],
                "jacobian_rank": h2_2["identifiability_report"]["structural_identifiability"]["jacobian_rank"],
                "n_parameters": h2_2["summary"]["n_parameters"],
                "fim_condition_number": h2_2["summary"]["fim_condition_number"],
                "n_point_estimates_allowed": h2_2["summary"]["n_point_estimates_allowed"],
            },
            "H2.3": {
                "verdict": h2_3["h2_3_acceptance_gate_evaluation"]["verdict"],
                "heldout_next_state_logloss_ratio_vs_persistence": h2_3["heldout_forecast"]["heldout_next_state_logloss_ratio_vs_persistence"],
                "conformal_empirical_coverage": h2_3["conformal_calibration"]["empirical_coverage"],
                "conformal_coverage_abs_error": h2_3["conformal_calibration"]["conformal_coverage_abs_error"],
            },
            "H3.3": {
                "verdict": h3_3["verdict"],
                "mskcc_ibs_adapted": h3_3["per_cohort"]["MSKCC-LUAD"]["ibs_adapted_baseline"],
                "mskcc_ibs_km_null": h3_3["per_cohort"]["MSKCC-LUAD"]["ibs_km_null"],
                "oncosg_ibs_adapted": h3_3["per_cohort"]["ONCOSG-LUAD"]["ibs_adapted_baseline"],
                "oncosg_ibs_km_null": h3_3["per_cohort"]["ONCOSG-LUAD"]["ibs_km_null"],
                "oncosg_van_houwelingen_slope": h3_3["per_cohort"]["ONCOSG-LUAD"]["van_houwelingen_slope_s_eval"],
                "oncosg_slope_ci95": h3_3["per_cohort"]["ONCOSG-LUAD"]["slope_ci95"]["van_houwelingen"],
            },
            "H4.1": {
                "verdict": h4_1["verdict"],
                "positivity_violations_unblocked": h4_1["acceptance_gate"]["positivity_violations_unblocked"],
                "n_queries": h4_1["acceptance_gate"]["n_queries"],
                "n_refused": h4_1["acceptance_gate"]["n_refused"],
            },
            "H4.2": {
                "verdict": h4_2["verdict"],
                "best_disagreement": h4_2["acceptance_gate"]["cross_seed_supported_action_disagreement_best"],
                "any_meeting_setting_beats_best_constant_dose": h4_2["acceptance_gate"]["any_meeting_setting_beats_best_constant_dose"],
            },
            "H4.3": {
                "verdict": h4_3["verdict"],
                "settings_satisfying_all_three_simultaneously": h4_3["acceptance_gate"]["settings_satisfying_all_three_simultaneously"],
                "best_disagreement": h4_3["acceptance_gate"]["best_disagreement"],
                "best_return_margin": h4_3["acceptance_gate"]["best_return_margin"],
            },
        },
        "capability_gates": cap_gates["capabilities"],
        "active_capabilities": cap_gates["active_capabilities"],
        "locked_capabilities": cap_gates["locked_capabilities"],
    }


def main() -> None:
    matrix = build_phase3_capability_matrix()
    out = ARTIFACTS / "phase3_capability_matrix.json"
    out.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} (active={matrix['active_capabilities']}, locked={len(matrix['locked_capabilities'])})")


if __name__ == "__main__":
    main()
