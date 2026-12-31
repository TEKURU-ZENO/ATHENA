"""Execute Phase 4.2 (WS-LONG): P4-H2.1, P4.2D live TCIA cohort feasibility audit, and P4-H2.2."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_longitudinal.p4_longitudinal import run_p4_h2_1_longitudinal_benchmark
from athena_registry import prepare_registered_run, save_run_manifest
from athena_simulation.reduced_ode import run_p4_h2_2_reduced_ode_suite

ARTIFACTS = ROOT / "artifacts"
TCIA_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


def audit_tcia_longitudinal_cohorts() -> dict[str, Any]:
    """Live TCIA NBIA API audit for quantitative serial lung imaging + dosing/RECIST linkage (P4.2D)."""
    collections = [
        ("RIDER Lung CT", "Test-retest same-day / short-interval repeat chest CT (~15 min apart); no systemic treatment dosing."),
        ("QIN LUNG CT", "CT segmentation benchmark for NSCLC lesions; imaging segmentation annotations without systemic treatment dosing schedules."),
        ("NSCLC-Radiomics", "Single baseline pre-treatment planning CT + survival outcomes; no serial post-treatment tumour-burden series."),
        ("Anti-PD-1_Lung", "Immunotherapy lung CT cohort; check longitudinal study dates and public dosing availability."),
        ("4D-Lung", "Longitudinal 4D-CT during chemoradiotherapy for locally advanced NSCLC; imaging series in TCIA without per-cycle systemic drug mg doses."),
        ("ACRIN-NSCLC-FDG-PET", "Multi-timepoint FDG-PET/CT during chemoradiation (ACRIN 6668); public TCIA image metadata lacks structured per-cycle dosing table."),
    ]
    audited: list[dict[str, Any]] = []
    usable_total = 0

    for col_name, clinical_note in collections:
        entry: dict[str, Any] = {
            "collection": col_name,
            "source_api": f"{TCIA_BASE}/getPatientStudy?Collection={col_name}",
            "license_status": "TCIA Public / CC-BY Open Access (collection-specific DUA)",
            "clinical_metadata_note": clinical_note,
        }
        try:
            r = requests.get(f"{TCIA_BASE}/getPatientStudy", params={"Collection": col_name}, timeout=25)
            r.raise_for_status()
            rows = r.json()
            by_patient: dict[str, set[str]] = {}
            for row in rows:
                pid = str(row.get("PatientID", ""))
                sdate = str(row.get("StudyDate", "") or row.get("StudyInstanceUID", ""))
                if pid:
                    by_patient.setdefault(pid, set()).add(sdate)
            n_patients = len(by_patient)
            n_ge3_studies = sum(1 for dates in by_patient.values() if len(dates) >= 3)
            max_studies = max((len(dates) for dates in by_patient.values()), default=0)
            entry.update({
                "api_status": "VERIFIED_LIVE",
                "n_patients": n_patients,
                "n_studies_total": len(rows),
                "n_patients_with_ge3_distinct_study_dates": n_ge3_studies,
                "max_distinct_studies_per_patient": max_studies,
                # TCIA NBIA image API exposes DICOM imaging studies; none of these public NBIA
                # tables provide structured quantitative RECIST sum-of-diameters + per-cycle drug
                # start/stop/mg dosing required by H2.1/P4.2D without manual segmentation + trial IPD linkage.
                "has_structured_recist_sum_diameters": False,
                "has_structured_treatment_dates_and_doses": False,
                "n_directly_admissible_for_inverse_ode": 0,
                "verdict": (
                    "MULTI_TIMEPOINT_IMAGING_PRESENT_BUT_MISSING_DOSING_AND_RECIST_TABLE"
                    if n_ge3_studies >= 30
                    else "INSUFFICIENT_LONGITUDINAL_TIMEPOINTS_OR_MISSING_DOSING"
                ),
            })
        except Exception as exc:  # noqa: BLE001
            entry.update({
                "api_status": f"ERROR: {exc}",
                "n_patients": 0,
                "n_patients_with_ge3_distinct_study_dates": 0,
                "n_directly_admissible_for_inverse_ode": 0,
                "verdict": "UNAVAILABLE_API_ERROR",
            })
        usable_total += int(entry.get("n_directly_admissible_for_inverse_ode", 0))
        audited.append(entry)

    return {
        "audit_id": "STAGE-4.2D-P4-203-LONGITUDINAL-COHORT-FEASIBILITY",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "admission_criteria": {
            "min_patients": 30,
            "min_serial_quantitative_scans": 3,
            "require_treatment_dates_and_dosing": True,
            "require_measurement_uncertainty_bounds": True,
        },
        "collections_audited": audited,
        "total_directly_admissible_patients": usable_total,
        "empirical_cohort_admissible": usable_total >= 30,
        "mechanistic_capability_recommendation": (
            "UNAVAILABLE_MISSING_DATA" if usable_total < 30 else "READY_FOR_EMPIRICAL_FIT"
        ),
        "scientific_conclusion": (
            "Public TCIA collections confirm that multi-timepoint lung CT/PET series exist "
            "(e.g. 4D-Lung, ACRIN-NSCLC-FDG-PET), but public NBIA endpoints do not provide "
            "linked structured RECIST lesion-diameter trajectories with per-cycle systemic drug "
            "start/stop dates and doses. Empirical ODE calibration remains blocked until a "
            "controlled clinical-trial IPD release (e.g., Project Data Sphere / Vivli / YODA "
            "NSCLC RECIST + dosing table) or segmented multi-visit CT+dosing linkage is acquired."
        ),
    }


def main() -> None:
    # 1. P4-H2.1 generalized longitudinal state estimation
    spec_h21, man_h21 = prepare_registered_run(
        "P4-H2.1",
        seed=20261225,
        tuning_datasets=["GDC-LONGITUDINAL-FOLLOWUPS"],
        evaluation_datasets=["GDC-LONGITUDINAL-FOLLOWUPS"],
        verify_hashes=False,
        model_version="p4-ws-long-v1",
        parameter_version="h2.3-matched-split",
    )
    h21_report = run_p4_h2_1_longitudinal_benchmark()
    h21_report["run_id"] = man_h21.run_id
    (ARTIFACTS / "p4_h2_1_longitudinal_report.json").write_text(
        json.dumps(h21_report, indent=2) + "\n", encoding="utf-8"
    )
    save_run_manifest(man_h21, metrics=h21_report["acceptance_gate"], status=h21_report["verdict"])

    # 2. P4.2D live TCIA feasibility study
    feas = audit_tcia_longitudinal_cohorts()
    (ARTIFACTS / "p4_longitudinal_cohort_feasibility.json").write_text(
        json.dumps(feas, indent=2) + "\n", encoding="utf-8"
    )

    # 3. P4-H2.2 reduced-parameter ODE identifiability suite
    spec_h22, man_h22 = prepare_registered_run(
        "P4-H2.2",
        seed=4220,
        tuning_datasets=["LV-PKPD-SIMULATOR"],
        evaluation_datasets=["LV-PKPD-SIMULATOR"],
        verify_hashes=False,
        model_version="p4-reduced-ode-v1",
        parameter_version="tier1a-tier1b-cadence-sweep",
    )
    h22_report = run_p4_h2_2_reduced_ode_suite()
    h22_report["run_id"] = man_h22.run_id
    h22_report["empirical_cohort_admissible"] = bool(feas["empirical_cohort_admissible"])
    c1 = bool(h22_report["schedule_identifiability_summary"]["tier1a_2param_quarterly_identifiable"])
    c2 = bool(feas["empirical_cohort_admissible"])
    h22_report["acceptance_gate"] = {
        "criterion_1_reduced_ode_quarterly_identifiable": c1,
        "criterion_2_empirical_cohort_admissible": c2,
        "verdict": "PASSED" if (c1 and c2) else "FAILED",
    }
    h22_report["verdict"] = h22_report["acceptance_gate"]["verdict"]
    (ARTIFACTS / "p4_h2_2_reduced_ode_identifiability.json").write_text(
        json.dumps(h22_report, indent=2) + "\n", encoding="utf-8"
    )
    save_run_manifest(man_h22, metrics=h22_report["acceptance_gate"], status=h22_report["verdict"])

    print(json.dumps({
        "P4-H2.1": h21_report["acceptance_gate"],
        "P4.2D_feasibility": {
            "empirical_cohort_admissible": feas["empirical_cohort_admissible"],
            "collections": [(c["collection"], c.get("n_patients"), c.get("n_patients_with_ge3_distinct_study_dates")) for c in feas["collections_audited"]],
        },
        "P4-H2.2": h22_report["acceptance_gate"],
    }, indent=2))


if __name__ == "__main__":
    main()
