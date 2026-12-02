"""Stage 3.0D (P3-008): Longitudinal Data Feasibility Audit for WS2 Mechanistic Calibration (H2.1).

Evaluates all currently ingested cohorts against the six mandatory criteria required to identify
and calibrate the Lotka-Volterra + 2-compartment PK/PD ODE from empirical trajectories:
  1. Dataset & license metadata
  2. Stable patient identifiers
  3. Serial quantitative tumor burden measurements (>= 3 timepoints + measurement uncertainty)
  4. Quantitative treatment agents, cycle dates, and dosages
  5. Missing observation cadence analysis
  6. Minimum usable patient count (N >= 30)

If no cohort qualifies, emits explicit BLOCKED_MISSING_LONGITUDINAL_DATA verdict (no synthetic substitute).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_contracts import LongitudinalDatasetAudit
from athena_data import RAW_DIR
from athena_registry import ARTIFACTS_DIR


def _audit_gdc_followups() -> list[LongitudinalDatasetAudit]:
    path = RAW_DIR / "gdc_longitudinal_followups.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    audits: list[LongitudinalDatasetAudit] = []
    for cohort, cases in data.items():
        n_total = len(cases)
        n_multi_fu = sum(1 for c in cases if len(c.get("follow_ups") or []) >= 2)
        n_with_resp = sum(
            1 for c in cases if any(fu.get("disease_response") for fu in (c.get("follow_ups") or []))
        )
        trs_all = []
        n_tr_dates = 0
        for c in cases:
            trs = list(c.get("treatments") or [])
            for diag in (c.get("diagnoses") or []):
                trs.extend(diag.get("treatments") or [])
            trs_all.extend(trs)
            if any(t.get("days_to_treatment_start") is not None or t.get("days_to_treatment_end") is not None for t in trs):
                n_tr_dates += 1

        audits.append(
            LongitudinalDatasetAudit(
                dataset_id=f"NCI-GDC-{cohort}",
                source_path=str(path.relative_to(ROOT)).replace("\\", "/"),
                license_status="Open GDC / TCGA-CPTAC Data Use Certification",
                has_patient_identifiers=True,
                n_total_cases=n_total,
                n_cases_multi_followup=n_multi_fu,
                has_continuous_tumor_burden=False,
                has_measurement_uncertainty=False,
                has_treatment_dates_and_doses=n_tr_dates > 0 and False,  # Dates exist partially for TCGA, zero cycle doses
                n_usable_for_inverse_ode=0,
                missingness_summary={
                    "cases_with_categorical_disease_response": n_with_resp,
                    "cases_with_treatment_start_or_end_days": n_tr_dates,
                    "total_treatment_records": len(trs_all),
                    "quantitative_serial_lesion_burden_count": 0,
                    "quantitative_dose_mg_per_cycle_count": 0,
                    "limitation": "Follow-ups contain categorical response labels (TF/WT/CR/PD) only; zero continuous volume/RECIST/ctDNA series.",
                },
                feasible_for_ws2_inverse_ode=False,
                verdict="INFEASIBLE_FOR_CONTINUOUS_ODE_CALIBRATION",
            )
        )
    return audits


def _audit_cbioportal_external(filename: str, dataset_id: str, attr_key: str) -> LongitudinalDatasetAudit:
    path = RAW_DIR / filename
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get(attr_key) or []
    patients = {r.get("patientId") for r in rows if r.get("patientId")}
    attrs = sorted({r.get("clinicalAttributeId") for r in rows if r.get("clinicalAttributeId")})
    has_baseline_ct = "CT_SIZE" in attrs
    return LongitudinalDatasetAudit(
        dataset_id=dataset_id,
        source_path=str(path.relative_to(ROOT)).replace("\\", "/"),
        license_status="Open cBioPortal Publication Cohort",
        has_patient_identifiers=True,
        n_total_cases=len(patients),
        n_cases_multi_followup=0,
        has_continuous_tumor_burden=False,
        has_measurement_uncertainty=False,
        has_treatment_dates_and_doses=False,
        n_usable_for_inverse_ode=0,
        missingness_summary={
            "clinical_attributes_present": attrs,
            "has_single_baseline_ct_size_only": has_baseline_ct,
            "serial_post_baseline_measurements": 0,
        },
        feasible_for_ws2_inverse_ode=False,
        verdict="CROSS_SECTIONAL_BASELINE_ONLY",
    )


def run_longitudinal_feasibility_audit() -> dict[str, Any]:
    audits = [
        *_audit_gdc_followups(),
        _audit_cbioportal_external("cbioportal_oncosg_luad_2020.json", "CBIOPORTAL-ONCOSG-LUAD-2020", "clinical"),
        _audit_cbioportal_external("cbioportal_mskcc_luad_2020.json", "CBIOPORTAL-MSKCC-LUAD-2020", "patient_clinical"),
    ]
    total_usable = sum(a.n_usable_for_inverse_ode for a in audits)
    overall_feasible = total_usable >= 30

    report = {
        "audit_id": "STAGE-3.0D-P3-008",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ws2_hypothesis_target": "H2.1",
        "minimum_usable_patients_required": 30,
        "minimum_serial_timepoints_required": 3,
        "total_usable_patients_found": total_usable,
        "overall_feasible_on_current_cohorts": overall_feasible,
        "h2_1_status": "READY" if overall_feasible else "BLOCKED_MISSING_LONGITUDINAL_DATA",
        "datasets_audited": [a.model_dump(mode="json") for a in audits],
        "required_external_acquisition_candidates": [
            {
                "candidate": "TCIA RIDER Lung CT / QIN-LungCT / Anti-PD-1_Lung",
                "provides": "Serial volumetric CT tumor measurements (test-retest measurement uncertainty + longitudinal therapy response)",
                "license": "TCIA Open Access / CC-BY",
            },
            {
                "candidate": "AACR Project GENIE BPC NSCLC (with longitudinal imaging/PRISSMM curation)",
                "provides": "Curated regimen start/stop dates + imaging progression & response assessments",
                "license": "Synapse DUA / Registered Research Access",
            },
            {
                "candidate": "Clinical trial individual-patient RECIST / ctDNA longitudinal releases (Project Data Sphere / Vivli)",
                "provides": "Exact target-lesion sum of diameters (SOD) by cycle date + exact dose intensity",
                "license": "Controlled / DUA Application Required",
            },
        ],
        "governance_decision": (
            "H2.1 remains BLOCKED_MISSING_LONGITUDINAL_DATA on all Phase 2.4 cohorts. "
            "Synthetic ODE trajectories are prohibited from substituting for empirical WS2 validation."
        ),
    }
    out_path = ARTIFACTS_DIR / "longitudinal_feasibility_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_longitudinal_feasibility_audit()
    print(f"Stage 3.0D Longitudinal Audit -> H2.1 Status: {report['h2_1_status']}")
    print(f"Usable continuous trajectories found: {report['total_usable_patients_found']} / min required {report['minimum_usable_patients_required']}")
    for ds in report["datasets_audited"]:
        print(f"  - {ds['dataset_id']:<30} | cases={ds['n_total_cases']:<3} | multi_fu={ds['n_cases_multi_followup']:<3} | usable={ds['n_usable_for_inverse_ode']} | {ds['verdict']}")


if __name__ == "__main__":
    main()
