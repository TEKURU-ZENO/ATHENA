"""ATHENA Data (Phase 2): audited cohort harmonisation with explicit missingness.

Rules (ATHENA-102):
1. Disease definition: lung ADENOCARCINOMA only. TCGA-LUAD by project; CPTAC-3 restricted to
   primary_site == "Bronchus and lung" AND primary_diagnosis containing "Adenocarcinoma".
2. No defaults and no imputation in this module. Missing stays NaN / None.
3. Each field has a fixed source-priority list; the source actually used is recorded per patient.
4. Cross-source joins use exact identifier equality only (GDC submitter_id == cBioPortal patientId).
   Every patient x source join is written to `data/processed/crosswalk_audit.csv` with its match status.
5. Patients without a usable overall-survival time are excluded and logged with the reason.
6. Mutation status is only defined for patients in the cBioPortal *sequenced* sample list; others are None.

Survival sources:
- TCGA-LUAD: cBioPortal `luad_tcga_pan_can_atlas_2018` OS_MONTHS / OS_STATUS (PanCanAtlas curated outcomes).
  GDC `days_to_last_follow_up` is missing for almost all TCGA-LUAD cases returned by the API.
- CPTAC-LUAD: GDC demographic.days_to_death / diagnoses.days_to_last_follow_up; fallback cBioPortal
  `luad_cptac_gdc` OS_MONTHS / OS_STATUS.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"
DAYS_PER_MONTH = 30.4375

LUAD_DRIVER_GENES = [
    "TP53", "KRAS", "EGFR", "STK11", "KEAP1", "BRAF", "PIK3CA", "MET", "ALK", "ERBB2",
    "NF1", "RB1", "CDKN2A", "SMARCA4", "ATM", "PTEN", "ARID1A", "NFE2L2", "RBM10", "SETD2",
]
ENTREZ_TO_SYMBOL = {
    7157: "TP53", 3845: "KRAS", 1956: "EGFR", 6794: "STK11", 9817: "KEAP1", 673: "BRAF", 5290: "PIK3CA",
    4233: "MET", 238: "ALK", 2064: "ERBB2", 4763: "NF1", 5925: "RB1", 1029: "CDKN2A", 6597: "SMARCA4",
    472: "ATM", 5728: "PTEN", 8289: "ARID1A", 4780: "NFE2L2", 8241: "RBM10", 29072: "SETD2",
}
CBIO_STUDY = {"TCGA-LUAD": "luad_tcga_pan_can_atlas_2018", "CPTAC-LUAD": "luad_cptac_gdc"}
CBIO_KEY = {"luad_tcga_pan_can_atlas_2018": "tcga", "luad_cptac_gdc": "cptac_gdc", "luad_cptac_2020": "cptac_2020"}


def load_raw_manifest_sha256() -> str:
    p = MANIFEST_DIR / "raw_data_manifest.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"


def parse_stage(raw: Any) -> tuple[str | None, float | None]:
    """Map AJCC stage text or ordinal digit (1..4) to numeric stage. Unparseable -> (raw, None)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None, None
    s = str(raw).strip().upper().replace("STAGE", "").strip()
    num_map = {"1": ("Stage I", 1.0), "2": ("Stage II", 2.0), "3": ("Stage III", 3.0), "4": ("Stage IV", 4.0)}
    if s in num_map:
        return num_map[s]
    table = [("IVB", 4.0), ("IVA", 4.0), ("IV", 4.0), ("IIIC", 3.0), ("IIIB", 3.0), ("IIIA", 3.0), ("III", 3.0),
             ("IIB", 2.0), ("IIA", 2.0), ("II", 2.0), ("IB", 1.0), ("IA3", 1.0), ("IA2", 1.0), ("IA1", 1.0), ("IA", 1.0), ("I", 1.0)]
    for key, val in table:
        if s == key:
            return f"Stage {key}", val
    return str(raw), None


def _num(v: Any) -> float | None:
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _cbio_clinical(cb: dict[str, Any], key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for c in cb.get(key, {}).get("clinical", []):
        out.setdefault(c["patientId"], {})[c["clinicalAttributeId"]] = c["value"]
    return out


def _cbio_mutations(cb: dict[str, Any], key: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for m in cb.get(key, {}).get("mutations", []):
        g = ENTREZ_TO_SYMBOL.get(m.get("entrezGeneId"))
        if g:
            out.setdefault(m["patientId"], set()).add(g)
    return out


def build_harmonized_real_cohorts(write: bool = True) -> pd.DataFrame:
    cptac = json.loads((RAW_DIR / "gdc_cptac3_cases.json").read_text(encoding="utf-8"))
    tcga = json.loads((RAW_DIR / "gdc_tcga_luad_cases.json").read_text(encoding="utf-8"))
    cb = json.loads((RAW_DIR / "cbioportal_luad_molecular.json").read_text(encoding="utf-8"))
    profiled = json.loads((RAW_DIR / "cbioportal_profiled_patients.json").read_text(encoding="utf-8"))
    wsi_path = PROCESSED_DIR / "wsi_nuclei_features.csv"
    wsi = pd.read_csv(wsi_path).set_index("submitter_id") if wsi_path.exists() else pd.DataFrame()

    clin = {k: _cbio_clinical(cb, k) for k in ("tcga", "cptac_gdc", "cptac_2020")}
    muts = {k: _cbio_mutations(cb, k) for k in ("tcga", "cptac_gdc")}

    rows, audit, excluded = [], [], []
    for cohort, cases in (("TCGA-LUAD", tcga), ("CPTAC-LUAD", cptac)):
        study = CBIO_STUDY[cohort]
        ckey = CBIO_KEY[study]
        seen: set[str] = set()
        for c in cases:
            sid = c.get("submitter_id")
            if not sid or sid in seen:
                continue
            seen.add(sid)
            diag = (c.get("diagnoses") or [{}])[0]
            dem = c.get("demographic") or {}
            exp = (c.get("exposures") or [{}])[0]
            if cohort == "CPTAC-LUAD":
                pdx = str(diag.get("primary_diagnosis") or "")
                if "adenocarcinoma" not in pdx.lower():
                    excluded.append({"submitter_id": sid, "cohort": cohort, "reason": f"histology: {pdx or 'missing'}"})
                    continue

            cbc = clin[ckey].get(sid)
            cb20 = clin["cptac_2020"].get(sid) if cohort == "CPTAC-LUAD" else None
            audit.append({"submitter_id": sid, "cohort": cohort, "source": f"cbioportal:{study}:clinical",
                          "match": "exact" if cbc is not None else "not_found"})
            if cohort == "CPTAC-LUAD":
                audit.append({"submitter_id": sid, "cohort": cohort, "source": "cbioportal:luad_cptac_2020:clinical",
                              "match": "exact" if cb20 is not None else "not_found"})
            cbc, cb20 = cbc or {}, cb20 or {}

            # ---- survival
            os_t, os_e, os_src = None, None, None
            if cohort == "TCGA-LUAD":
                m, st = _num(cbc.get("OS_MONTHS")), cbc.get("OS_STATUS")
                if m is not None and st:
                    os_t, os_e, os_src = m * DAYS_PER_MONTH, str(st).startswith("1"), f"cbioportal:{study}:OS"
            else:
                dd, fu = _num(dem.get("days_to_death")), _num(diag.get("days_to_last_follow_up"))
                vs = str(dem.get("vital_status") or "")
                if vs == "Dead" and dd is not None:
                    os_t, os_e, os_src = dd, True, "gdc:days_to_death"
                elif vs == "Alive" and fu is not None:
                    os_t, os_e, os_src = fu, False, "gdc:days_to_last_follow_up"
                else:
                    m, st = _num(cbc.get("OS_MONTHS")), cbc.get("OS_STATUS")
                    if m is not None and st:
                        os_t, os_e, os_src = m * DAYS_PER_MONTH, str(st).startswith("1"), f"cbioportal:{study}:OS"
            if os_t is None or os_t <= 0:
                excluded.append({"submitter_id": sid, "cohort": cohort, "reason": "no usable overall-survival time"})
                continue

            # ---- covariates (priority lists; first non-missing wins; source recorded)
            def first(cands: list[tuple[str, Any]]) -> tuple[Any, str | None]:
                for src, v in cands:
                    if v is not None and not (isinstance(v, float) and np.isnan(v)) and v != "":
                        return v, src
                return None, None

            age_dx = _num(diag.get("age_at_diagnosis"))
            age, age_src = first([("gdc:age_at_index", _num(dem.get("age_at_index"))),
                                  ("gdc:age_at_diagnosis", age_dx / 365.25 if age_dx else None),
                                  (f"cbioportal:{study}:AGE", _num(cbc.get("AGE"))),
                                  ("cbioportal:luad_cptac_2020:AGE", _num(cb20.get("AGE")))])
            stage_raw, stage_src = first([("gdc:ajcc_pathologic_stage", diag.get("ajcc_pathologic_stage")),
                                          (f"cbioportal:{study}:AJCC_PATHOLOGIC_TUMOR_STAGE", cbc.get("AJCC_PATHOLOGIC_TUMOR_STAGE")),
                                          ("cbioportal:luad_cptac_2020:STAGE", cb20.get("STAGE"))])
            stage_label, stage_num = parse_stage(stage_raw)
            pky, pky_src = first([("gdc:pack_years_smoked", _num(exp.get("pack_years_smoked"))),
                                  ("cbioportal:luad_cptac_2020:PACK_YEARS_SMOKED", _num(cb20.get("PACK_YEARS_SMOKED")))])
            sex, sex_src = first([("gdc:gender", dem.get("gender")), (f"cbioportal:{study}:SEX", cbc.get("SEX"))])

            # ---- omics
            is_prof = sid in set(profiled.get(study, []))
            audit.append({"submitter_id": sid, "cohort": cohort, "source": f"cbioportal:{study}:sequenced",
                          "match": "exact" if is_prof else "not_found"})
            pat_muts = sorted(muts[ckey].get(sid, set())) if is_prof else None

            # ---- pathology (real WSI-derived; TCGA only)
            has_wsi = (not wsi.empty) and sid in wsi.index
            audit.append({"submitter_id": sid, "cohort": cohort, "source": "gdc:wsi_fullres_tiles",
                          "match": "exact" if has_wsi else "not_found"})

            row: dict[str, Any] = {
                "patient_key": f"{cohort}:{sid}", "submitter_id": sid, "case_id": c.get("case_id"), "cohort": cohort,
                "os_time_days": round(float(os_t), 1), "os_event": int(bool(os_e)), "survival_source": os_src,
                "age_years": age, "age_source": age_src,
                "sex": (str(sex).lower() if sex else None), "sex_source": sex_src,
                "stage_label": stage_label, "stage_numeric": stage_num, "stage_source": stage_src,
                "pack_years": pky, "pack_years_source": pky_src,
                "omics_profiled": int(is_prof),
                "driver_mutations_csv": ",".join(pat_muts) if pat_muts is not None else None,
                "n_driver_mutations": (len(pat_muts) if pat_muts is not None else np.nan),
                "has_wsi_features": int(has_wsi),
            }
            for g in LUAD_DRIVER_GENES:
                row[f"mut_{g}"] = (1.0 if g in pat_muts else 0.0) if pat_muts is not None else np.nan
            if has_wsi:
                for col, val in wsi.loc[sid].items():
                    row[f"wsi_{col}"] = val
            rows.append(row)

    df = pd.DataFrame(rows)
    if write:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_DIR / "harmonized_real_oncology_cohort.csv", index=False)
        pd.DataFrame(audit).to_csv(PROCESSED_DIR / "crosswalk_audit.csv", index=False)
        pd.DataFrame(excluded).to_csv(PROCESSED_DIR / "cohort_exclusions.csv", index=False)
        missingness_report(df).to_csv(PROCESSED_DIR / "missingness_report.csv", index=False)
        stale = PROCESSED_DIR / "real_longitudinal_trajectories.csv"
        if stale.exists():
            stale.unlink()  # Phase-1 artefact: formula-generated 'observations'. Removed.
    return df


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["age_years", "sex", "stage_numeric", "pack_years", "n_driver_mutations", "has_wsi_features"]
    out = []
    for cohort, g in df.groupby("cohort"):
        for c in cols:
            miss = int((g[c] == 0).sum()) if c == "has_wsi_features" else int(g[c].isna().sum())
            out.append({"cohort": cohort, "field": c, "n": len(g), "n_missing": miss, "pct_missing": round(100 * miss / len(g), 1)})
    return pd.DataFrame(out)


def patient_folds(df: pd.DataFrame, k: int = 5, seed: int = 0) -> np.ndarray:
    """Patient-level stratified (by event) fold assignment. One row per patient is asserted."""
    assert df["patient_key"].is_unique, "duplicate patients"
    rng = np.random.default_rng(seed)
    folds = np.empty(len(df), dtype=np.int64)
    for ev in (0, 1):
        idx = np.where(df["os_event"].to_numpy() == ev)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % k
    return folds


def treatment_episodes(cohort_df: pd.DataFrame) -> pd.DataFrame:
    """Real treatment records (type/agent/start/end days) from GDC for the harmonised patients.

    These contain no per-episode tumour measurements, so they cannot form (s, a, r, s') RL transitions.
    """
    keep = set(cohort_df["submitter_id"])
    rows = []
    for name in ("gdc_cptac3_cases.json", "gdc_tcga_luad_cases.json"):
        for c in json.loads((RAW_DIR / name).read_text(encoding="utf-8")):
            if c.get("submitter_id") not in keep:
                continue
            for d in c.get("diagnoses") or []:
                for t in d.get("treatments") or []:
                    rows.append({"submitter_id": c["submitter_id"], "treatment_type": t.get("treatment_type"),
                                 "agents": t.get("therapeutic_agents"), "treatment_or_therapy": t.get("treatment_or_therapy"),
                                 "days_start": _num(t.get("days_to_treatment_start")), "days_end": _num(t.get("days_to_treatment_end"))})
    return pd.DataFrame(rows)


def verify_wsi_tiles_integrity() -> dict[str, Any]:
    """Verify every full-resolution WSI tile on disk against its SHA-256 hash and dimensions."""
    from PIL import Image

    m_path = MANIFEST_DIR / "wsi_fullres_tiles_manifest.json"
    recs = [r for r in json.loads(m_path.read_text(encoding="utf-8")) if "error" not in r]
    verified, missing, mismatched = 0, 0, 0
    for r in recs:
        p = ROOT / r["tile_path"]
        if not p.exists():
            missing += 1
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        w, h = Image.open(p).size
        if digest != r["sha256"] or w <= 0 or h <= 0:
            mismatched += 1
        else:
            verified += 1
    return {
        "manifest_tiles": len(recs),
        "verified_on_disk": verified,
        "missing_on_disk": missing,
        "hash_or_dim_mismatch": mismatched,
    }


def verify_full_manifest_integrity() -> dict[str, Any]:
    """Independently hash and verify every external source file in raw_data_manifest.json."""
    m_path = MANIFEST_DIR / "raw_data_manifest.json"
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    source_checks = []
    n_verified, n_missing, n_mismatch = 0, 0, 0
    for src in manifest.get("external_sources", []):
        rel_clean = src["file"].replace("\\\\", "/").replace("\\", "/")
        f_path = ROOT / rel_clean
        if not f_path.exists():
            n_missing += 1
            source_checks.append({"name": src["name"], "status": "MISSING", "file": rel_clean})
            continue
        h = hashlib.sha256()
        with f_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        digest = h.hexdigest()
        ok = digest == src["sha256"]
        if ok:
            n_verified += 1
        else:
            n_mismatch += 1
        source_checks.append({
            "name": src["name"],
            "file": rel_clean,
            "status": "VERIFIED" if ok else "HASH_MISMATCH",
            "expected_sha256": src["sha256"],
            "actual_sha256": digest,
        })
    wsi_check = verify_wsi_tiles_integrity()
    return {
        "manifest_file_sha256": load_raw_manifest_sha256(),
        "synthetic_data_used": manifest.get("synthetic_data_used"),
        "n_sources": len(source_checks),
        "n_verified": n_verified,
        "n_missing": n_missing,
        "n_mismatch": n_mismatch,
        "source_checks": source_checks,
        "wsi_fullres_tiles_check": wsi_check,
        "all_verified": (n_missing == 0 and n_mismatch == 0 and wsi_check["missing_on_disk"] == 0 and wsi_check["hash_or_dim_mismatch"] == 0),
    }


def verify_crosswalk_and_exclusions() -> dict[str, Any]:
    """Independently reconcile raw GDC case counts, exclusions, crosswalk audit, and final cohort events."""
    cptac_raw = json.loads((RAW_DIR / "gdc_cptac3_cases.json").read_text(encoding="utf-8"))
    tcga_raw = json.loads((RAW_DIR / "gdc_tcga_luad_cases.json").read_text(encoding="utf-8"))
    df = build_harmonized_real_cohorts(write=False)
    cw = pd.read_csv(PROCESSED_DIR / "crosswalk_audit.csv")
    ex = pd.read_csv(PROCESSED_DIR / "cohort_exclusions.csv")

    raw_unique = len({c["submitter_id"] for c in cptac_raw if c.get("submitter_id")}) + len({c["submitter_id"] for c in tcga_raw if c.get("submitter_id")})
    excl_counts = ex.groupby(["cohort", "reason"]).size().to_dict()
    excl_formatted = {f"{k[0]} | {k[1]}": int(v) for k, v in excl_counts.items()}

    # Event & survival source reconciliation
    surv_summary = (
        df.groupby(["cohort", "survival_source"])
        .agg(n_patients=("patient_key", "count"), n_events=("os_event", "sum"), median_os_days=("os_time_days", "median"))
        .reset_index()
        .to_dict(orient="records")
    )
    allowed_match = set(cw["match"].unique()).issubset({"exact", "not_found"})
    return {
        "raw_unique_cases_total": raw_unique,
        "harmonized_included_total": len(df),
        "excluded_total": len(ex),
        "reconciles_raw_equals_included_plus_excluded": raw_unique == (len(df) + len(ex)),
        "exclusion_breakdown": excl_formatted,
        "crosswalk_rows": len(cw),
        "strict_exact_or_notfound_joins_only": allowed_match,
        "survival_source_breakdown": surv_summary,
    }


def load_oncosg_external_cohort() -> pd.DataFrame | None:
    """Load independent OncoSG LUAD 2020 cohort (`luad_oncosg_2020`) with identical column schema."""
    p = RAW_DIR / "cbioportal_oncosg_luad_2020.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    clin: dict[str, dict[str, Any]] = {}
    for c in raw.get("clinical", []):
        clin.setdefault(c["patientId"], {})[c["clinicalAttributeId"]] = c["value"]
    muts: dict[str, set[str]] = {}
    for m in raw.get("mutations", []):
        g = ENTREZ_TO_SYMBOL.get(m.get("entrezGeneId"))
        if g and m.get("patientId"):
            muts.setdefault(m["patientId"], set()).add(g)
    sequenced = set(raw.get("sequenced_patients", []))

    rows = []
    for pid, attrs in sorted(clin.items()):
        m_os, st_os = _num(attrs.get("OS_MONTHS")), attrs.get("OS_STATUS")
        if m_os is None or m_os <= 0 or not st_os:
            continue
        stage_label, stage_num = parse_stage(attrs.get("STAGE"))
        is_prof = pid in sequenced
        pat_muts = sorted(muts.get(pid, set())) if is_prof else None
        sex = attrs.get("SEX")
        row: dict[str, Any] = {
            "patient_key": f"ONCOSG-LUAD:{pid}",
            "submitter_id": pid,
            "cohort": "ONCOSG-LUAD",
            "os_time_days": round(float(m_os * DAYS_PER_MONTH), 1),
            "os_event": int(str(st_os).startswith("1")),
            "survival_source": "cbioportal:luad_oncosg_2020:OS",
            "age_years": _num(attrs.get("AGE")),
            "sex": str(sex).lower() if sex else None,
            "stage_label": stage_label,
            "stage_numeric": stage_num,
            "pack_years": _num(attrs.get("SMOKING_PACK_YEARS")),
            "omics_profiled": int(is_prof),
            "driver_mutations_csv": ",".join(pat_muts) if pat_muts is not None else None,
            "n_driver_mutations": (len(pat_muts) if pat_muts is not None else np.nan),
        }
        for g in LUAD_DRIVER_GENES:
            row[f"mut_{g}"] = (1.0 if g in pat_muts else 0.0) if pat_muts is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def load_mskcc_external_cohort() -> pd.DataFrame | None:
    """Load independent MSKCC LUAD 2020 cohort (`luad_mskcc_2020`) with identical column schema."""
    p = RAW_DIR / "cbioportal_mskcc_luad_2020.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    clin: dict[str, dict[str, Any]] = {}
    for c in raw.get("patient_clinical", []):
        clin.setdefault(c["patientId"], {})[c["clinicalAttributeId"]] = c["value"]
    for c in raw.get("sample_clinical", []):
        # Sample-level PATHOLOGIC_STAGE (only set if not already present)
        clin.setdefault(c["patientId"], {}).setdefault(c["clinicalAttributeId"], c["value"])
    muts: dict[str, set[str]] = {}
    for m in raw.get("mutations", []):
        g = ENTREZ_TO_SYMBOL.get(m.get("entrezGeneId"))
        if g and m.get("patientId"):
            muts.setdefault(m["patientId"], set()).add(g)
    sequenced = set(raw.get("sequenced_patients", []))

    rows = []
    for pid, attrs in sorted(clin.items()):
        m_os, st_os = _num(attrs.get("OS_MONTHS")), attrs.get("OS_STATUS")
        if m_os is None or m_os <= 0 or not st_os:
            continue
        stage_label, stage_num = parse_stage(attrs.get("PATHOLOGIC_STAGE"))
        is_prof = pid in sequenced
        pat_muts = sorted(muts.get(pid, set())) if is_prof else None
        sex = attrs.get("SEX")
        row: dict[str, Any] = {
            "patient_key": f"MSKCC-LUAD:{pid}",
            "submitter_id": pid,
            "cohort": "MSKCC-LUAD",
            "os_time_days": round(float(m_os * DAYS_PER_MONTH), 1),
            "os_event": int(str(st_os).startswith("1")),
            "survival_source": "cbioportal:luad_mskcc_2020:OS",
            "age_years": _num(attrs.get("AGE_AT_SURGERY")),
            "sex": str(sex).lower() if sex else None,
            "stage_label": stage_label,
            "stage_numeric": stage_num,
            "pack_years": _num(attrs.get("SMOKING_PACK_YEARS")),
            "omics_profiled": int(is_prof),
            "driver_mutations_csv": ",".join(pat_muts) if pat_muts is not None else None,
            "n_driver_mutations": (len(pat_muts) if pat_muts is not None else np.nan),
        }
        for g in LUAD_DRIVER_GENES:
            row[f"mut_{g}"] = (1.0 if g in pat_muts else 0.0) if pat_muts is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
