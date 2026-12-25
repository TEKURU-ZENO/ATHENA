"""ATHENA WS1 Stage 3.1B closeout (P3-102I): why H1.1 failed.

H1.1 is registered FAILED and stays FAILED. Nothing here re-opens the locked test, re-tunes an
arm, or proposes a replacement threshold. The question is narrower and prior to any new
hypothesis: WHY does the pathology representation fail to transfer across the hematoxylin
split, and is "stain" even the right name for what the split captures?

Six diagnostics, none of which depends on the survival label alone:

  D1 confounding        is hematoxylin intensity entangled with preparation type, site, stage?
  D2 domain readout     can preparation type / site be predicted from the morphology features?
  D3 stage structure    is the light/dark split imbalanced in stage, and does that explain it?
  D4 normalization      does Macenko/Vahadane alter segmentation and morphology distributions?
  D5 failure modes      which tiles fail normalization, and do failures cluster by prep/site?
  D6 partition stability is cross-stain C = 0.4938 a stable estimate or partition noise?

Reads only artifacts already produced by the Stage 3.1B run. No new model is fitted on the
locked test split.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
DOCS = ROOT / "docs"

HYPOTHESIS_ID = "H1.1"
STAGE = "3.1B-P3-102I-FAILURE-ANALYSIS"

MORPH_FEATURES = [
    "n_nuclei", "nuclei_per_10k_tissue_px", "area_rel_mean", "area_cv",
    "eccentricity_mean", "solidity_mean", "frac_small_round", "frac_large",
    "frac_elongated", "frac_other", "mean_degree", "edge_len_rel_mean",
    "large_small_round_contact", "same_class_edge_frac",
]
# hematoxylin_mean is deliberately excluded above: it defines the split, so including it
# would make the domain-readout diagnostic circular.


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------

def load_patient_frame() -> pd.DataFrame:
    """Patient table: partitions + morphology features + slide preparation type."""
    parts = json.loads((MANIFESTS / "ws1_patient_partitions.json").read_text())
    df = pd.DataFrame(parts["patients"])

    feats = pd.read_csv(PROCESSED / "wsi_nuclei_features.csv")
    df = df.merge(feats, on="submitter_id", how="left", suffixes=("", "_feat"))

    prep = slide_preparation_map()
    df["prep_prefix"] = df["submitter_id"].map(lambda s: prep.get(s, {}).get("prefix"))
    df["prep_group"] = df["prep_prefix"].map(
        lambda p: "DX_FFPE" if p == "DX" else ("FROZEN_BS_TS" if p in ("BS", "TS") else None)
    )
    df["stage_major"] = df["stage_label"].map(_major_stage)
    return df


def _major_stage(label: Any) -> str | None:
    if not isinstance(label, str):
        return None
    s = label.replace("Stage ", "").strip().upper()
    for roman in ("IV", "III", "II", "I"):
        if s.startswith(roman):
            return roman
    return None


def slide_preparation_map() -> dict[str, dict[str, Any]]:
    """Map submitter_id -> slide preparation prefix parsed from the GDC slide filename.

    TCGA slide barcodes end in DX# (diagnostic FFPE), BS# or TS# (frozen sections). Preparation
    type changes tissue appearance far more than stain lot does, which is exactly why it must be
    separated from "stain" before any cross-stain claim is made.
    """
    meta = json.loads((RAW / "gdc_wsi_slide_metadata.json").read_text())
    entries = meta.get("TCGA-LUAD", meta) if isinstance(meta, dict) else meta
    out: dict[str, dict[str, Any]] = {}
    import re

    # Barcode tail looks like TCGA-05-4245-01A-01-BS1.<uuid>.svs -- the DX/BS/TS token is the
    # last hyphen-delimited field before the uuid, so match it rather than index into split().
    pat = re.compile(r"-(DX|BS|TS)\d*[A-Z]?\.", re.IGNORECASE)
    for rec in entries:
        fname = rec.get("file_name", "")
        m = pat.search(fname)
        prefix = m.group(1).upper() if m else None
        for case in rec.get("cases", []):
            sid = case.get("submitter_id")
            if not sid:
                continue
            ann = _pathologist_annotations(case)
            prev = out.get(sid)
            # Prefer a diagnostic slide record when a patient has several slides.
            if prev is None or (prefix == "DX" and prev.get("prefix") != "DX"):
                out[sid] = {"prefix": prefix, "file_name": fname, **ann}
    return out


def _pathologist_annotations(case: dict[str, Any]) -> dict[str, Any]:
    """GDC slide-level pathologist percentages, averaged over a case's slides."""
    keys = ["percent_tumor_nuclei", "percent_stromal_cells",
            "percent_lymphocyte_infiltration", "percent_necrosis"]
    acc: dict[str, list[float]] = {k: [] for k in keys}
    for sample in case.get("samples", []):
        for portion in sample.get("portions", []):
            for slide in portion.get("slides", []):
                for k in keys:
                    v = slide.get(k)
                    if isinstance(v, (int, float)):
                        acc[k].append(float(v))
    return {k: (float(np.mean(v)) if v else None) for k, v in acc.items()}


# --------------------------------------------------------------------------------------
# D1 - confounding structure of the stain split
# --------------------------------------------------------------------------------------

def _eta_squared(groups: list[np.ndarray]) -> float:
    """Proportion of variance in the outcome explained by group membership."""
    allv = np.concatenate(groups)
    if allv.size < 2:
        return float("nan")
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups if len(g))
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def diagnose_confounding(df: pd.DataFrame) -> dict[str, Any]:
    """Is the hematoxylin split a stain axis, or a preparation/site axis wearing its clothes?"""
    out: dict[str, Any] = {}
    hema = "hematoxylin_mean"

    # Preparation type
    prep_groups = {g: sub[hema].dropna().to_numpy() for g, sub in df.groupby("prep_group")}
    prep_groups = {k: v for k, v in prep_groups.items() if len(v) >= 3}
    if len(prep_groups) >= 2:
        vals = list(prep_groups.values())
        H, p = stats.kruskal(*vals)
        u_stat, u_p = (stats.mannwhitneyu(vals[0], vals[1]) if len(vals) == 2 else (np.nan, np.nan))
        out["hematoxylin_by_preparation"] = {
            "groups": {k: {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                       for k, v in prep_groups.items()},
            "kruskal_H": float(H), "kruskal_p": float(p),
            "mannwhitney_p": float(u_p) if np.isfinite(u_p) else None,
            "eta_squared": _eta_squared(vals),
        }

    # Tissue source site
    tss_groups = [sub[hema].dropna().to_numpy() for _, sub in df.groupby("tss_code") if sub[hema].notna().sum() >= 3]
    if len(tss_groups) >= 2:
        H, p = stats.kruskal(*tss_groups)
        out["hematoxylin_by_tss"] = {
            "n_sites_with_ge3_patients": len(tss_groups),
            "n_distinct_sites": int(df["tss_code"].nunique()),
            "kruskal_H": float(H), "kruskal_p": float(p),
            "eta_squared": _eta_squared(tss_groups),
        }

    # Stain batch x preparation contingency
    ct = pd.crosstab(df["h1_1_stain_batch"], df["prep_group"])
    if ct.shape == (2, 2):
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        odds, fisher_p = stats.fisher_exact(ct.to_numpy())
        out["stain_batch_vs_preparation"] = {
            "contingency": ct.to_dict(),
            "chi2": float(chi2), "chi2_p": float(p),
            "odds_ratio": float(odds), "fisher_p": float(fisher_p),
            "cramers_v": float(np.sqrt(chi2 / ct.to_numpy().sum())),
        }

    # Stain batch x stage
    ct_stage = pd.crosstab(df["h1_1_stain_batch"], df["stage_major"])
    if ct_stage.shape[0] == 2 and ct_stage.shape[1] >= 2:
        chi2, p, dof, _ = stats.chi2_contingency(ct_stage)
        out["stain_batch_vs_stage"] = {
            "contingency": ct_stage.to_dict(), "chi2": float(chi2), "chi2_p": float(p),
        }

    # Does the stain batch itself carry prognostic signal?
    sub = df.dropna(subset=["os_event"])
    ct_evt = pd.crosstab(sub["h1_1_stain_batch"], sub["os_event"])
    if ct_evt.shape == (2, 2):
        odds, fp = stats.fisher_exact(ct_evt.to_numpy())
        out["stain_batch_vs_event"] = {
            "contingency": ct_evt.to_dict(), "odds_ratio": float(odds), "fisher_p": float(fp),
        }
    return out


# --------------------------------------------------------------------------------------
# D2 - can the domain be read off the morphology features?
# --------------------------------------------------------------------------------------

def diagnose_domain_predictability(df: pd.DataFrame, seed: int = 42, n_perm: int = 200) -> dict[str, Any]:
    """Train a classifier to recover preparation type / site from morphology features alone.

    If a representation intended to describe tumour biology lets you recover WHICH LAB
    PREPARED THE SLIDE, the representation encodes acquisition, and any cross-domain survival
    transfer built on it is measuring the batch as much as the tumour. Significance is judged
    against a label-permutation null rather than the 0.5 nominal, because these splits are
    small and mildly imbalanced.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out: dict[str, Any] = {}
    feats = [f for f in MORPH_FEATURES if f in df.columns]

    def _cv_auc(X: np.ndarray, y: np.ndarray, rng_seed: int) -> tuple[float, float]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rng_seed)
        oof = np.zeros(len(y), dtype=float)
        for tr, te in skf.split(X, y):
            pipe = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(max_iter=2000, C=1.0),
            )
            pipe.fit(X[tr], y[tr])
            oof[te] = pipe.predict_proba(X[te])[:, 1]
        return float(roc_auc_score(y, oof)), float(balanced_accuracy_score(y, (oof > 0.5).astype(int)))

    # --- preparation type (DX FFPE vs frozen BS/TS) ---
    sub = df.dropna(subset=["prep_group"]).copy()
    X = sub[feats].to_numpy(dtype=float)
    y = (sub["prep_group"] == "DX_FFPE").astype(int).to_numpy()
    if len(np.unique(y)) == 2 and y.sum() >= 10:
        auc, bacc = _cv_auc(X, y, seed)
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(n_perm):
            yp = rng.permutation(y)
            try:
                null.append(_cv_auc(X, yp, seed)[0])
            except ValueError:
                continue
        null_arr = np.asarray(null)
        out["predict_preparation_from_morphology"] = {
            "n": int(len(y)), "n_positive_DX": int(y.sum()),
            "features_used": feats,
            "cv_auc": auc, "cv_balanced_accuracy": bacc,
            "permutation_null_mean_auc": float(null_arr.mean()),
            "permutation_null_p": float((null_arr >= auc).mean()),
            "interpretation": (
                "AUC well above the permutation null means the Phase 2 morphology features "
                "encode slide preparation, not tumour biology alone."
            ),
        }

    # --- tissue source site (one-vs-rest for the larger sites) ---
    site_counts = df["tss_code"].value_counts()
    big_sites = [s for s, c in site_counts.items() if c >= 10]
    site_res: dict[str, Any] = {}
    for site in big_sites:
        y_s = (df["tss_code"] == site).astype(int).to_numpy()
        X_s = df[feats].to_numpy(dtype=float)
        if y_s.sum() < 5:
            continue
        try:
            auc_s, bacc_s = _cv_auc(X_s, y_s, seed)
        except ValueError:
            continue
        site_res[str(site)] = {"n_positive": int(y_s.sum()), "cv_auc": auc_s,
                               "cv_balanced_accuracy": bacc_s}
    if site_res:
        aucs = [v["cv_auc"] for v in site_res.values()]
        out["predict_tissue_source_site_one_vs_rest"] = {
            "sites_tested": site_res,
            "mean_auc": float(np.mean(aucs)),
            "max_auc": float(np.max(aucs)),
            "n_sites_auc_above_0_70": int(sum(a > 0.70 for a in aucs)),
        }

    # --- multiclass site recovery ---
    sub2 = df[df["tss_code"].isin(big_sites)]
    if len(big_sites) >= 3 and len(sub2) >= 30:
        Xm = sub2[feats].to_numpy(dtype=float)
        ym = sub2["tss_code"].to_numpy()
        skf = StratifiedKFold(n_splits=min(5, int(pd.Series(ym).value_counts().min())),
                              shuffle=True, random_state=seed)
        preds = np.empty(len(ym), dtype=object)
        for tr, te in skf.split(Xm, ym):
            pipe = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1),
            )
            pipe.fit(Xm[tr], ym[tr])
            preds[te] = pipe.predict(Xm[te])
        bacc = float(balanced_accuracy_score(ym, preds.astype(str)))
        out["predict_site_multiclass"] = {
            "n": int(len(ym)), "n_classes": len(big_sites),
            "chance_balanced_accuracy": 1.0 / len(big_sites),
            "cv_balanced_accuracy": bacc,
            "ratio_over_chance": bacc * len(big_sites),
        }
    return out


# --------------------------------------------------------------------------------------
# D3 - stage structure of the split
# --------------------------------------------------------------------------------------

def diagnose_stage_structure(df: pd.DataFrame) -> dict[str, Any]:
    """H1.1's failure criterion names Stage explicitly; quantify its distribution here."""
    out: dict[str, Any] = {}
    sub = df.dropna(subset=["stage_major"])
    dist = (
        pd.crosstab(sub["h1_1_stain_batch"], sub["stage_major"], normalize="index")
        .round(4).to_dict()
    )
    out["stage_distribution_by_stain_batch"] = dist
    counts = pd.crosstab(sub["h1_1_stain_batch"], sub["stage_major"])
    out["stage_counts_by_stain_batch"] = counts.to_dict()

    late = sub["stage_major"].isin(["III", "IV"]).astype(int)
    ct = pd.crosstab(sub["h1_1_stain_batch"], late)
    if ct.shape == (2, 2):
        odds, p = stats.fisher_exact(ct.to_numpy())
        out["late_stage_by_stain_batch"] = {
            "contingency": ct.to_dict(), "odds_ratio": float(odds), "fisher_p": float(p),
        }

    # Pathologist-annotated tissue composition by stain batch: a biological reference that
    # does not depend on our segmentation at all.
    prep = slide_preparation_map()
    for key in ["percent_tumor_nuclei", "percent_stromal_cells",
                "percent_lymphocyte_infiltration", "percent_necrosis"]:
        df[key] = df["submitter_id"].map(lambda s, k=key: prep.get(s, {}).get(k))
    comp: dict[str, Any] = {}
    for key in ["percent_tumor_nuclei", "percent_stromal_cells",
                "percent_lymphocyte_infiltration", "percent_necrosis"]:
        g = [sub2[key].dropna().to_numpy() for _, sub2 in df.groupby("h1_1_stain_batch")]
        g = [x for x in g if len(x) >= 3]
        if len(g) == 2:
            u, p = stats.mannwhitneyu(g[0], g[1])
            comp[key] = {
                "light_mean": float(g[0].mean()), "dark_mean": float(g[1].mean()),
                "n_light": int(len(g[0])), "n_dark": int(len(g[1])),
                "mannwhitney_p": float(p),
            }
    out["pathologist_tissue_composition_by_stain_batch"] = comp
    return out


# --------------------------------------------------------------------------------------
# D4 - does normalization perturb the segmentation itself?
# --------------------------------------------------------------------------------------

def _largest_tile_cache() -> Path | None:
    caches = sorted(PROCESSED.glob("ws1_h1_1_tile_cache_*.pkl"), key=lambda p: -p.stat().st_size)
    return caches[0] if caches else None


def diagnose_normalization_perturbation(max_tiles: int = 400) -> dict[str, Any]:
    """Compare raw vs Macenko vs Vahadane nuclei tables on identical tiles.

    H1.2's failure criterion forbids phenotypes that collapse to intensity proxies. The same
    concern applies backwards: if normalization shifts the segmentation, then the A1/A2 arms
    were never a pure colour intervention and their survival comparison is not clean.
    """
    cache_path = _largest_tile_cache()
    if cache_path is None:
        return {"status": "NO_TILE_CACHE_FOUND"}

    with open(cache_path, "rb") as fh:
        cache = pickle.load(fh)

    rows: list[dict[str, Any]] = []
    for tile_path, rec in list(cache.items())[:max_tiles]:
        views = rec.get("views", {})
        if "raw" not in views:
            continue
        entry = {"tile": tile_path, "submitter_id": rec.get("submitter_id")}
        ok = True
        for view in ("raw", "macenko", "vahadane"):
            vlist = views.get(view)
            if not vlist or not isinstance(vlist[0], dict) or "df" not in vlist[0]:
                ok = False
                break
            d = vlist[0]["df"]
            if not isinstance(d, pd.DataFrame) or d.empty:
                ok = False
                break
            entry[f"{view}_n"] = int(len(d))
            entry[f"{view}_area"] = float(d["area_px"].median())
            entry[f"{view}_ecc"] = float(d["eccentricity"].mean())
            entry[f"{view}_sol"] = float(d["solidity"].mean())
            entry[f"{view}_hema"] = float(d["hematoxylin_mean"].mean())
        if ok:
            rows.append(entry)

    if not rows:
        return {"status": "NO_COMPARABLE_VIEWS", "cache": cache_path.name}

    t = pd.DataFrame(rows)
    out: dict[str, Any] = {"cache_file": cache_path.name, "n_tiles_compared": int(len(t))}
    for view in ("macenko", "vahadane"):
        block: dict[str, Any] = {}
        for metric, label in [("n", "nucleus_count"), ("area", "median_area_px"),
                              ("ecc", "mean_eccentricity"), ("sol", "mean_solidity"),
                              ("hema", "mean_hematoxylin")]:
            a = t[f"raw_{metric}"].to_numpy(dtype=float)
            b = t[f"{view}_{metric}"].to_numpy(dtype=float)
            diff = b - a
            w = stats.wilcoxon(a, b) if np.any(diff != 0) else None
            denom = np.where(np.abs(a) > 1e-9, np.abs(a), np.nan)
            block[label] = {
                "raw_mean": float(a.mean()), f"{view}_mean": float(b.mean()),
                "mean_abs_relative_change": float(np.nanmean(np.abs(diff) / denom)),
                "pearson_r": float(np.corrcoef(a, b)[0, 1]),
                "spearman_r": float(stats.spearmanr(a, b).statistic),
                "wilcoxon_p": float(w.pvalue) if w is not None else None,
            }
        out[view] = block

    out["interpretation"] = (
        "A colour-only intervention should leave nucleus count and shape essentially fixed "
        "(relative change near 0, rank correlation near 1). Departures mean the A1/A2 arms "
        "changed the measured morphology, so their survival deltas confound colour with "
        "segmentation behaviour."
    )
    return out


# --------------------------------------------------------------------------------------
# D5 - normalization failure modes
# --------------------------------------------------------------------------------------

def diagnose_normalization_failures(df: pd.DataFrame) -> dict[str, Any]:
    """Characterise the 20 Macenko / 14 Vahadane failures recorded in the locked report."""
    rep_path = ARTIFACTS / "h1_1_report.json"
    if not rep_path.exists():
        return {"status": "NO_H1_1_REPORT"}
    rep = json.loads(rep_path.read_text())
    fails = rep.get("normalization_failures_full_cohort", {})
    records = fails.get("failure_records_sample", [])

    out: dict[str, Any] = {
        "total_tiles_processed": fails.get("total_tiles_processed"),
        "macenko_failures": fails.get("macenko_failures"),
        "vahadane_failures": fails.get("vahadane_failures"),
        "macenko_failure_rate": fails.get("macenko_failure_rate"),
        "vahadane_failure_rate": fails.get("vahadane_failure_rate"),
        "macenko_reasons": fails.get("macenko_failure_reasons"),
        "vahadane_reasons": fails.get("vahadane_failure_reasons"),
    }

    if records:
        rdf = pd.DataFrame(records)
        sid_col = next((c for c in ("submitter_id", "patient_key", "tile_path", "tile")
                        if c in rdf.columns), None)
        if sid_col:
            if sid_col in ("tile_path", "tile"):
                rdf["submitter_id"] = rdf[sid_col].astype(str).str.extract(r"(TCGA-[\w]{2}-[\w]{4})")
            elif sid_col == "patient_key":
                rdf["submitter_id"] = rdf[sid_col].astype(str).str.split(":").str[-1]
            meta = df.set_index("submitter_id")[["prep_group", "tss_code", "h1_1_stain_batch"]]
            rdf = rdf.join(meta, on="submitter_id")
            out["failures_by_preparation"] = rdf["prep_group"].value_counts(dropna=False).to_dict()
            out["failures_by_stain_batch"] = rdf["h1_1_stain_batch"].value_counts(dropna=False).to_dict()
            out["n_distinct_patients_affected"] = int(rdf["submitter_id"].nunique())
            cohort_prep = df["prep_group"].value_counts(normalize=True).to_dict()
            out["cohort_preparation_baseline_fraction"] = {k: round(v, 4) for k, v in cohort_prep.items()}
    out["interpretation"] = (
        "Failures are a selection mechanism: tiles that cannot be normalized are dropped or "
        "fall back to raw, so the A1/A2 arms are evaluated on a slightly different tile "
        "population than A0. If failures concentrate in one preparation group, the arms are "
        "not comparing like with like."
    )
    return out


# --------------------------------------------------------------------------------------
# D6 - is the headline number stable under repartitioning?
# --------------------------------------------------------------------------------------

def diagnose_partition_stability(df: pd.DataFrame, n_repeats: int = 200, seed: int = 42) -> dict[str, Any]:
    """Re-estimate cross-stain transfer under many random hematoxylin-median repartitions.

    Uses the SAME Cox estimator and the SAME patient-level A0 morphology features as H1.1, but
    reshuffles which patients land in the light and dark halves. This does not re-open the
    locked test: it asks how much of 0.4938 is signal and how much is the variance of a
    27-patient / 8-event estimate.
    """
    from athena_core import CoxRidge, concordance_index

    feats = [f for f in MORPH_FEATURES if f in df.columns]
    sub = df.dropna(subset=["os_event"]).copy()
    time_candidates = ("os_time_days", "os_time", "os_days", "os_months", "overall_survival_days")
    time_col = next((c for c in time_candidates if c in sub.columns), None)
    if time_col is None:
        harmonized = PROCESSED / "harmonized_real_oncology_cohort.csv"
        if harmonized.exists():
            h = pd.read_csv(harmonized)
            id_col = next((c for c in ("submitter_id", "patient_id", "patient_key") if c in h.columns), None)
            tcol = next((c for c in time_candidates if c in h.columns), None)
            if id_col and tcol:
                if id_col == "patient_key":
                    h["submitter_id"] = h[id_col].astype(str).str.split(":").str[-1]
                    id_col = "submitter_id"
                sub = sub.merge(h[[id_col, tcol]].rename(columns={id_col: "submitter_id"}),
                                on="submitter_id", how="left")
                time_col = tcol
    if time_col is None:
        return {"status": "NO_SURVIVAL_TIME_COLUMN_AVAILABLE"}

    sub = sub.dropna(subset=[time_col])
    X_all = sub[feats].to_numpy(dtype=float)
    X_all = np.where(np.isfinite(X_all), X_all, np.nan)
    col_med = np.nanmedian(X_all, axis=0)
    inds = np.where(np.isnan(X_all))
    X_all[inds] = np.take(col_med, inds[1])
    t_all = sub[time_col].to_numpy(dtype=float)
    e_all = sub["os_event"].to_numpy(dtype=int)
    hema = sub["hematoxylin_mean"].to_numpy(dtype=float)

    def _one_split(light_mask: np.ndarray) -> list[float]:
        res = []
        for train_mask in (light_mask, ~light_mask):
            eval_mask = ~train_mask
            if e_all[train_mask].sum() < 5 or e_all[eval_mask].sum() < 3:
                continue
            mu = X_all[train_mask].mean(axis=0)
            sd = X_all[train_mask].std(axis=0)
            sd = np.where(sd > 1e-9, sd, 1.0)
            Xtr = (X_all[train_mask] - mu) / sd
            Xev = (X_all[eval_mask] - mu) / sd
            try:
                m = CoxRidge(penalty=2.0).fit(Xtr, t_all[train_mask], e_all[train_mask])
                r = m.predict_risk(Xev)
                c = concordance_index(t_all[eval_mask], r, e_all[eval_mask])
                if np.isfinite(c):
                    res.append(float(c))
            except Exception:
                continue
        return res

    observed = _one_split(hema <= np.median(hema))

    rng = np.random.default_rng(seed)
    null_cs: list[float] = []
    for _ in range(n_repeats):
        perm = rng.permutation(len(hema))
        mask = np.zeros(len(hema), dtype=bool)
        mask[perm[: len(hema) // 2]] = True
        null_cs.extend(_one_split(mask))

    null_arr = np.asarray(null_cs, dtype=float)
    obs_mean = float(np.mean(observed)) if observed else float("nan")
    return {
        "n_patients": int(len(sub)),
        "n_events": int(e_all.sum()),
        "features_used": feats,
        "observed_hematoxylin_split_cross_c": observed,
        "observed_mean_cross_c": obs_mean,
        "random_repartition": {
            "n_splits_evaluated": int(null_arr.size),
            "mean_c": float(null_arr.mean()),
            "sd_c": float(null_arr.std(ddof=1)),
            "p05": float(np.percentile(null_arr, 5)),
            "p50": float(np.percentile(null_arr, 50)),
            "p95": float(np.percentile(null_arr, 95)),
        },
        "observed_percentile_within_random": (
            float((null_arr <= obs_mean).mean()) if np.isfinite(obs_mean) else None
        ),
        "interpretation": (
            "If random repartitions produce a C-index spread that comfortably spans the "
            "observed hematoxylin-split value, then the reported cross-stain degradation is "
            "within partition noise and is not evidence of a specifically STAIN-driven effect."
        ),
    }


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------

def run_failure_analysis(write: bool = True, n_repeats: int = 200) -> dict[str, Any]:
    import time

    df = load_patient_frame()
    print(f"[H1.1-FA] patients={len(df)} with prep_group={df['prep_group'].notna().sum()}", flush=True)

    report: dict[str, Any] = {
        "stage": STAGE,
        "hypothesis_id": HYPOTHESIS_ID,
        "hypothesis_status": "FAILED (immutable; this analysis does not re-open it)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "locked_test_reopened": False,
        "n_patients": int(len(df)),
        "scope": (
            "Explanatory diagnostics over existing Stage 3.1B artifacts. No model selection, "
            "no threshold change, no new evaluation on the H1.1 locked test split."
        ),
    }

    print("[H1.1-FA] D1 confounding", flush=True)
    report["D1_confounding_structure"] = diagnose_confounding(df)
    print("[H1.1-FA] D2 domain predictability", flush=True)
    report["D2_domain_predictability"] = diagnose_domain_predictability(df)
    print("[H1.1-FA] D3 stage structure", flush=True)
    report["D3_stage_structure"] = diagnose_stage_structure(df)
    print("[H1.1-FA] D4 normalization perturbation", flush=True)
    report["D4_normalization_perturbation"] = diagnose_normalization_perturbation()
    print("[H1.1-FA] D5 failure modes", flush=True)
    report["D5_normalization_failures"] = diagnose_normalization_failures(df)
    print("[H1.1-FA] D6 partition stability", flush=True)
    report["D6_partition_stability"] = diagnose_partition_stability(df, n_repeats=n_repeats)

    if write:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / "h1_1_failure_analysis.json").write_text(
            json.dumps(report, indent=2, default=str)
        )
    return report
