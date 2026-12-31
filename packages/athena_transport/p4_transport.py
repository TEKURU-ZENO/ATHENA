"""ATHENA Phase 4 WS-VALID (P4-401 / P4-H3.2): Shrunk Calibration-Slope & Baseline-Hazard Transport.

Evaluates pre-registered Empirical-Bayes shrunk slope + Breslow baseline-hazard adaptation
(Protocol A-Shrunk) on a genuinely untouched external LUAD survival cohort
(`CBIOPORTAL_UNTOUCHED_LUAD_EXTERNAL_2023`, 100% patient-disjoint from historical MSKCC-2020
and OncoSG-2020, with >= 60 evaluation events on S_eval).

Zero hyperparameter tuning or model selection is performed on S_eval, ONCOSG-LUAD, or MSKCC-LUAD.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from athena_core import CoxRidge, concordance_index, integrated_brier_score
from athena_multimodal import FoldImputerScaler
from athena_transport import (
    _breslow_baseline,
    _select_penalty_cv,
    _survival_from_baseline,
    _van_houwelingen_slope,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

UNTOUCHED_COHORT_PATH = RAW / "cbioportal_untouched_luad_external.json"
CLINICAL_TRANSPORT_FEATURES = ["age_years", "stage_numeric", "sex_male"]
SHRINKAGE_PRIOR_EVENTS = 25.0
SPLIT_SEED = 4401


def _parse_stage_numeric(raw_stage: Any) -> float:
    if raw_stage is None:
        return float("nan")
    s = str(raw_stage).strip().upper()
    if not s or s in {"NA", "UNKNOWN", "NOT REPORTED"}:
        return float("nan")
    m = re.search(r"STAGE\s*(IV|III|II|I|[1-4])", s)
    if not m:
        m = re.match(r"^(IV|III|II|I|[1-4])", s)
    if not m:
        return float("nan")
    tok = m.group(1)
    return {"I": 1.0, "1": 1.0, "II": 2.0, "2": 2.0, "III": 3.0, "3": 3.0, "IV": 4.0, "4": 4.0}.get(tok, float("nan"))


def load_untouched_external_luad_df(path: Path | None = None) -> pd.DataFrame:
    """Load the deduplicated untouched external LUAD cohort into a clean survival DataFrame."""
    target = path or UNTOUCHED_COHORT_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for rec in raw.get("patients", []):
        os_m = rec.get("OS_MONTHS")
        os_st = rec.get("OS_STATUS")
        if os_m is None or os_st is None:
            continue
        try:
            os_days = float(os_m) * 30.4375
        except (TypeError, ValueError):
            continue
        if not np.isfinite(os_days) or os_days <= 0:
            continue
        event = 1 if str(os_st).strip().startswith("1") else 0
        age_raw = rec.get("AGE_AT_DOS_BX") or rec.get("AGE")
        try:
            age_f = float(age_raw) if age_raw is not None else float("nan")
        except (TypeError, ValueError):
            age_f = float("nan")
        sex_raw = str(rec.get("SEX", "")).strip().lower()
        sex_male = 1.0 if sex_raw.startswith("m") else (0.0 if sex_raw.startswith("f") else float("nan"))
        stage_num = _parse_stage_numeric(rec.get("PSTAGE") or rec.get("CSTAGE"))
        rows.append({
            "patient_id": str(rec.get("patientId")),
            "age_years": age_f,
            "stage_numeric": stage_num,
            "sex_male": sex_male,
            "os_time_days": os_days,
            "os_event": event,
        })
    return pd.DataFrame(rows)


def _bootstrap_vh_slope_ci(
    lp: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    *,
    n_boot: int = 400,
    seed: int = 4402,
) -> tuple[float, list[float]]:
    point_raw = _van_houwelingen_slope(t, e, lp)
    point = float(point_raw) if point_raw is not None else float("nan")
    rng = np.random.default_rng(seed)
    n = len(lp)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if int(e[idx].sum()) < 8:
            continue
        v_raw = _van_houwelingen_slope(t[idx], e[idx], lp[idx])
        if v_raw is not None and np.isfinite(v_raw):
            vals.append(float(v_raw))
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))
    return point, [float(lo), float(hi)]


def run_p4_h3_2_untouched_transport(
    *,
    untouched_path: Path | None = None,
    split_seed: int = SPLIT_SEED,
    shrinkage_k0: float = SHRINKAGE_PRIOR_EVENTS,
) -> dict[str, Any]:
    """Run single locked Protocol A-Shrunk external transport evaluation on untouched LUAD cohort."""
    # 1. Fit source model strictly on internal calibration pool (TCGA-LUAD + CPTAC-LUAD)
    src_df = pd.read_csv(PROCESSED / "harmonized_real_oncology_cohort.csv")
    src_df["sex_male"] = (src_df["sex"].astype(str).str.lower().str[0] == "m").astype(float)
    ok_src = src_df["os_time_days"].notna() & src_df["os_event"].notna() & (src_df["os_time_days"] > 0)
    src_df = src_df.loc[ok_src].reset_index(drop=True)

    X_src = src_df[CLINICAL_TRANSPORT_FEATURES].to_numpy(dtype=float)
    t_src = src_df["os_time_days"].to_numpy(dtype=float)
    e_src = src_df["os_event"].to_numpy(dtype=int)

    selected_l2 = _select_penalty_cv(X_src, t_src, e_src)
    scaler = FoldImputerScaler().fit(X_src)
    X_src_s = scaler.transform(X_src)
    cox = CoxRidge(penalty=selected_l2).fit(X_src_s, t_src, e_src)
    lp_src = cox.predict_risk(X_src_s)
    t_src_b, H0_src = _breslow_baseline(t_src, e_src, lp_src)

    # 2. Load genuinely untouched external LUAD cohort & verify strict patient-disjoint S_cal / S_eval split
    ext_df = load_untouched_external_luad_df(untouched_path)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(ext_df))
    half = len(ext_df) // 2
    cal_df = ext_df.iloc[perm[:half]].reset_index(drop=True)
    eval_df = ext_df.iloc[perm[half:]].reset_index(drop=True)

    cal_ids = set(cal_df["patient_id"].tolist())
    eval_ids = set(eval_df["patient_id"].tolist())
    assert not (cal_ids & eval_ids), "S_cal and S_eval overlap violated"

    X_cal = scaler.transform(cal_df[CLINICAL_TRANSPORT_FEATURES].to_numpy(dtype=float))
    t_cal = cal_df["os_time_days"].to_numpy(dtype=float)
    e_cal = cal_df["os_event"].to_numpy(dtype=int)
    lp_cal = cox.predict_risk(X_cal)

    X_eval = scaler.transform(eval_df[CLINICAL_TRANSPORT_FEATURES].to_numpy(dtype=float))
    t_eval = eval_df["os_time_days"].to_numpy(dtype=float)
    e_eval = eval_df["os_event"].to_numpy(dtype=int)
    lp_eval = cox.predict_risk(X_eval)

    # 3. Empirical-Bayes shrunk calibration slope + Breslow baseline hazard fit strictly on S_cal
    raw_gamma_opt = _van_houwelingen_slope(t_cal, e_cal, lp_cal)
    raw_gamma_cal = float(raw_gamma_opt) if (raw_gamma_opt is not None and np.isfinite(raw_gamma_opt) and raw_gamma_opt > 0) else 1.0
    n_events_cal = float(e_cal.sum())
    w_shrink = float(n_events_cal / (n_events_cal + shrinkage_k0))
    shrunk_gamma = float(w_shrink * raw_gamma_cal + (1.0 - w_shrink) * 1.0)
    lp_cal_adapted = shrunk_gamma * lp_cal
    lp_eval_adapted = shrunk_gamma * lp_eval
    t_cal_b, H0_cal = _breslow_baseline(t_cal, e_cal, lp_cal_adapted)

    # 4. Evaluate on untouched S_eval
    t_max_eval = float(np.quantile(t_eval, 0.90))
    time_grid = np.linspace(float(np.min(t_eval)) + 1.0, max(t_max_eval, 2.0), 12)
    S_unadapted = _survival_from_baseline(t_src_b, H0_src, lp_eval, time_grid)
    S_adapted = _survival_from_baseline(t_cal_b, H0_cal, lp_eval_adapted, time_grid)

    ibs_unadp_dict = integrated_brier_score(t_eval, e_eval, S_unadapted, time_grid)
    ibs_adp_dict = integrated_brier_score(t_eval, e_eval, S_adapted, time_grid)
    ibs_unadapted = float(ibs_unadp_dict["integrated_brier_score"])
    ibs_adapted = float(ibs_adp_dict["integrated_brier_score"])
    ibs_km_null = float(ibs_adp_dict["integrated_brier_km_null"])
    c_eval = float(concordance_index(t_eval, lp_eval_adapted, e_eval))

    # Calibration-in-the-large: Observed vs Expected events across S_eval
    H0_at_eval = np.interp(t_eval, t_cal_b, H0_cal, left=0.0, right=H0_cal[-1] if len(H0_cal) else 0.0)
    expected_events = float(np.sum(H0_at_eval * np.exp(np.clip(lp_eval_adapted, -10.0, 10.0))))
    observed_events = float(e_eval.sum())
    abs_log_oe = float(abs(np.log(max(observed_events, 1.0) / max(expected_events, 1e-6))))

    vh_slope_eval, vh_slope_ci95 = _bootstrap_vh_slope_ci(lp_eval_adapted, t_eval, e_eval)
    slope_ci_contains_one = bool(vh_slope_ci95[0] <= 1.0 <= vh_slope_ci95[1])

    c1_power = bool(int(e_eval.sum()) >= 60)
    c2_ibs = bool(ibs_adapted < ibs_km_null)
    c3_oe = bool(abs_log_oe <= 0.2231)
    c4_slope = slope_ci_contains_one
    verdict = "PASSED" if (c1_power and c2_ibs and c3_oe and c4_slope) else "FAILED"

    return {
        "stage": "4.4-WS-VALID-P4-401",
        "hypothesis_id": "P4-H3.2",
        "protocol": (
            "Protocol A-Shrunk: source CoxRidge beta fixed from TCGA+CPTAC; empirical-Bayes shrunk "
            "slope gamma (k0=25 prior events toward 1.0) and Breslow baseline H0 fitted strictly "
            "on S_cal and applied unchanged to disjoint S_eval."
        ),
        "source_selected_l2": float(selected_l2),
        "split_seed": split_seed,
        "calibration_patient_ids": sorted(cal_ids),
        "evaluation_patient_ids": sorted(eval_ids),
        "untouched_external_cohort": {
            "dataset_id": "UNTOUCHED-LUAD-EXTERNAL-2023",
            "n_total": int(len(ext_df)),
            "n_cal": int(len(cal_df)),
            "events_cal": int(e_cal.sum()),
            "n_eval": int(len(eval_df)),
            "events_eval": int(e_eval.sum()),
            "c_index_eval": c_eval,
            "raw_gamma_cal": raw_gamma_cal,
            "shrinkage_weight": w_shrink,
            "shrunk_gamma_applied": shrunk_gamma,
            "ibs_source_baseline_unadapted": float(ibs_unadapted),
            "ibs_adapted_shrunk": float(ibs_adapted),
            "ibs_km_null": float(ibs_km_null),
            "external_ibs_minus_km_null": float(ibs_adapted - ibs_km_null),
            "observed_events_eval": observed_events,
            "expected_events_eval": expected_events,
            "abs_log_observed_over_expected": abs_log_oe,
            "van_houwelingen_slope_eval": vh_slope_eval,
            "van_houwelingen_slope_ci95": vh_slope_ci95,
            "slope_ci_contains_one": slope_ci_contains_one,
        },
        "acceptance_gate": {
            "criterion_1_eval_events_ge_60": c1_power,
            "criterion_2_ibs_lt_km_null": c2_ibs,
            "criterion_3_abs_log_oe_le_02231": c3_oe,
            "criterion_4_slope_ci95_contains_one": c4_slope,
            "verdict": verdict,
        },
        "verdict": verdict,
        "provenance_origins": ["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
    }
