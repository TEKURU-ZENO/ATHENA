"""Execute Phase 4.4 (WS-VALID P4-H3.2 & WS-TWIN P4-H4.1) and persist locked artifacts & manifests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_registry import prepare_registered_run, save_run_manifest
from athena_transport.p4_transport import run_p4_h3_2_untouched_transport
from athena_twin.p4_probabilistic_twin import run_p4_h4_1_twin_verification

ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    # 1. P4-H3.2 untouched external survival transport (with runtime disjoint S_cal / S_eval boundary check)
    h32_report = run_p4_h3_2_untouched_transport()
    _, man_h32 = prepare_registered_run(
        "P4-H3.2",
        seed=4401,
        tuning_datasets=["TCGA-LUAD", "CPTAC-LUAD"],
        evaluation_datasets=["UNTOUCHED-LUAD-EXTERNAL-2023"],
        adaptation_patient_ids=set(h32_report["calibration_patient_ids"]),
        evaluation_patient_ids=set(h32_report["evaluation_patient_ids"]),
        verify_hashes=False,
        model_version="p4-protocol-a-shrunk-v1",
        parameter_version="eb-shrink-k0-25",
    )
    h32_report["run_id"] = man_h32.run_id
    # Remove bulky raw ID lists from final JSON report after runtime disjoint verification
    h32_report["n_cal_ids_verified_disjoint"] = len(h32_report.pop("calibration_patient_ids"))
    h32_report["n_eval_ids_verified_disjoint"] = len(h32_report.pop("evaluation_patient_ids"))
    (ARTIFACTS / "p4_h3_2_transport_report.json").write_text(
        json.dumps(h32_report, indent=2) + "\n", encoding="utf-8"
    )
    save_run_manifest(man_h32, metrics=h32_report["acceptance_gate"], status=h32_report["verdict"])

    # 2. P4-H4.1 probabilistic patient-state twin verification
    _, man_h41 = prepare_registered_run(
        "P4-H4.1",
        seed=20261225,
        tuning_datasets=["GDC-LONGITUDINAL-FOLLOWUPS"],
        evaluation_datasets=["GDC-LONGITUDINAL-FOLLOWUPS"],
        verify_hashes=False,
        model_version="p4-probabilistic-twin-v1",
        parameter_version="ctmc-h2.3-conformal-ledger",
    )
    h41_report = run_p4_h4_1_twin_verification()
    h41_report["run_id"] = man_h41.run_id
    (ARTIFACTS / "p4_h4_1_twin_verification.json").write_text(
        json.dumps(h41_report, indent=2) + "\n", encoding="utf-8"
    )
    save_run_manifest(man_h41, metrics=h41_report["acceptance_gate"], status=h41_report["verdict"])

    print(json.dumps({
        "P4-H3.2": {
            "verdict": h32_report["verdict"],
            "cohort": h32_report["untouched_external_cohort"],
            "gate": h32_report["acceptance_gate"],
        },
        "P4-H4.1": {
            "verdict": h41_report["verdict"],
            "ledger": h41_report["ledger_summary"],
            "paired_vs_static": h41_report["paired_vs_static_baseline"],
            "gate": h41_report["acceptance_gate"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
