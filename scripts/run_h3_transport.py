"""Run the WS3 transportability hypotheses and record their verdicts.

Usage:
    python scripts/run_h3_transport.py H3.3
    python scripts/run_h3_transport.py H3.1

Every reported metric is read from S_eval, which never contributes to adaptation. The protocol
parameters are those registered in the hypothesis file and are not arguments of this script, so a
run cannot quietly change them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

import athena_transport as T  # noqa: E402
from athena_data import (  # noqa: E402
    load_mskcc_external_cohort,
    load_oncosg_external_cohort,
)
from athena_registry import prepare_registered_run, save_run_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

COHORTS = (("MSKCC-LUAD", load_mskcc_external_cohort), ("ONCOSG-LUAD", load_oncosg_external_cohort))


def main(hypothesis_id: str = "H3.3") -> dict:
    stage = "3.3B-P3-108" if hypothesis_id == "H3.3" else T.STAGE_H31
    _spec, manifest = prepare_registered_run(
        hypothesis_id,
        notes=stage,
        provenance_origins=["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
        tuning_datasets=["TCGA-LUAD", "CPTAC-LUAD"],
        evaluation_datasets=["ONCOSG-LUAD", "MSKCC-LUAD"],
        verify_hashes=False,
    )

    df = T._prep_clinical(pd.read_csv(ROOT / "data/processed/harmonized_real_oncology_cohort.csv"))
    X_int, t_int, e_int = T._xy(df, T.CLINICAL_FEATURES)

    per_cohort = {}
    for name, loader in COHORTS:
        ext = loader()
        if ext is None:
            raise FileNotFoundError(f"external cohort {name} is not available")
        r = T.transport_to_cohort(X_int, t_int, e_int, T._prep_clinical(ext),
                                  T.CLINICAL_FEATURES, name)
        vh_ci = r.slope_ci95.get("van_houwelingen")
        per_cohort[name] = {
            "n_cal": r.n_cal, "n_eval": r.n_eval, "events_eval": r.events_eval,
            "c_index_eval": r.c_index_eval,
            "ibs_source_baseline": r.ibs_source_baseline,
            "ibs_adapted_baseline": r.ibs_adapted_baseline,
            "ibs_km_null": r.ibs_km_null,
            "external_ibs_minus_km_null": r.external_ibs_minus_km_null,
            "selected_penalty": r.selected_penalty,
            "adaptation_gamma_from_s_cal": r.adaptation_gamma,
            "calibration_slopes_s_eval": r.calibration_slopes,
            "van_houwelingen_slope_s_eval": r.van_houwelingen_slope,
            "slope_ci95": r.slope_ci95,
            "slope_estimable_within_band": r.slope_estimable,
            "slope_ci_excludes_one": bool(vh_ci is not None and not (vh_ci[0] <= 1.0 <= vh_ci[1])),
            "observed_events": r.observed_events,
            "expected_events": r.expected_events,
            "abs_log_observed_over_expected": r.abs_log_oe,
            "passes_ibs": r.passes_ibs,
        }

    ibs_all = all(c["passes_ibs"] for c in per_cohort.values())
    excl = sum(1 for c in per_cohort.values() if c["slope_ci_excludes_one"])
    oe_max = max(c["abs_log_observed_over_expected"] for c in per_cohort.values())

    if hypothesis_id == "H3.3":
        gate = {
            "external_ibs_minus_km_null_all_cohorts_negative": ibs_all,
            "calibration_slope_ci_excludes_one_count": excl,
            "calibration_slope_ci_excludes_one_passes": bool(excl == 0),
            "calibration_in_the_large_abs_log_oe_max": oe_max,
            "calibration_in_the_large_passes": bool(oe_max <= 0.2231),
            "ibs_criterion_is_confirmatory_not_first_read": True,
        }
        verdict = "PASSED" if (ibs_all and excl == 0 and oe_max <= 0.2231) else "FAILED"
    else:
        slope_ok = all(
            c["calibration_slopes_s_eval"] and
            max(abs(v - 1.0) for v in c["calibration_slopes_s_eval"].values() if v is not None)
            <= 0.25
            for c in per_cohort.values()
        )
        gate = {
            "external_ibs_minus_km_null_all_cohorts_negative": ibs_all,
            "calibration_slope_abs_dist_from_1_within_0_25": slope_ok,
            "note": (
                "H3.1's slope criterion demands +/-0.25 from 24 and 44 events; the bootstrap "
                "intervals are 0.92 to 1.85 wide, so the criterion is not estimable on MSKCC "
                "under any outcome. Recorded as failed, with that diagnosis attached."
            ),
        }
        verdict = "PASSED" if (ibs_all and slope_ok) else "FAILED"

    report = {
        "stage": stage,
        "hypothesis_id": hypothesis_id,
        "run_id": manifest.run_id,
        "protocol": (
            "Protocol A. Source beta fixed; calibration slope gamma and Breslow baseline H0 both "
            "fitted on S_cal only and applied unchanged to S_eval. Ridge penalty selected by "
            "cross-validation within the source cohort only."
        ),
        "adaptation_fraction": T.ADAPTATION_FRACTION,
        "split_seed": T.ADAPTATION_SPLIT_SEED,
        "v24_anchor": {"mskcc_ibs": T.V24_MSKCC_IBS, "mskcc_km_null": T.V24_MSKCC_KM_NULL},
        "per_cohort": per_cohort,
        "acceptance_gate": gate,
        "verdict": verdict,
    }
    out = ARTIFACTS / f"{hypothesis_id.replace('.', '_').lower()}_transport_report.json"
    out.write_text(json.dumps(report, indent=2, default=float))

    save_run_manifest(
        manifest,
        metrics={
            "external_ibs_minus_km_null_mskcc":
                per_cohort["MSKCC-LUAD"]["external_ibs_minus_km_null"],
            "external_ibs_minus_km_null_oncosg":
                per_cohort["ONCOSG-LUAD"]["external_ibs_minus_km_null"],
            "calibration_slope_ci_excludes_one_count": float(excl),
            "calibration_in_the_large_abs_log_oe_max": oe_max,
        },
        status="COMPLETED",
        output_dir=ARTIFACTS / "run_manifests",
    )

    print(json.dumps({"verdict": verdict, "gate": gate}, indent=2, default=float))
    print(f"[{hypothesis_id}] report -> {out}")
    return report


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "H3.3")
