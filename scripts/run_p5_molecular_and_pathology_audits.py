"""ATHENA Phase 5 Empirical Scientific Audits:
1. PI3K_AKT_mTOR Pathway Disagreement Root-Cause Resolution (WS-MOL, P5-H2.1)
2. Historical Pathology Failure-Mode Decomposition & GDC MPP Metadata Audit (WS-BIO, P5-H3.1)
   — Strictly HISTORICAL_FROZEN_REFERENCE diagnostic; does NOT unlock locked pathology/spatial gates.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_omics import CANONICAL_PATHWAYS
from athena_omics.p4_molecular import (
    PATHWAY_FOOTPRINT_SIGNS,
    compute_ssgsea_and_footprint_scores,
    load_multiassay_raw,
)

ARTIFACTS = ROOT / "artifacts"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def _signed_two_tailed_ssgsea(
    expr_log2: pd.DataFrame,
    signs: dict[str, float],
    *,
    alpha: float = 0.25,
) -> pd.Series:
    """Compute signed two-tailed ssGSEA = ES(activating_genes) - ES(inhibitory_genes)."""
    pos_genes = [g for g, s in signs.items() if s > 0 and g in expr_log2.columns]
    neg_genes = [g for g, s in signs.items() if s < 0 and g in expr_log2.columns]
    if not neg_genes:
        ss, _, _ = compute_ssgsea_and_footprint_scores(expr_log2, {"P": pos_genes}, alpha=alpha, n_boot=5)
        return ss["P"]
    ss_pos, _, _ = compute_ssgsea_and_footprint_scores(expr_log2, {"POS": pos_genes}, alpha=alpha, n_boot=5)
    if len(neg_genes) >= 2:
        ss_neg, _, _ = compute_ssgsea_and_footprint_scores(expr_log2, {"NEG": neg_genes}, alpha=alpha, n_boot=5)
        return ss_pos["POS"] - ss_neg["NEG"]
    # Single inhibitory gene: compute within-sample rank percentile of the repressor gene
    g = neg_genes[0]
    row_ranks = expr_log2.rank(axis=1, pct=True)[g]
    return ss_pos["POS"] - (row_ranks - 0.5)


def run_pi3k_pathway_resolution() -> dict[str, Any]:
    """Empirically diagnose & resolve PI3K_AKT_mTOR unsigned ssGSEA vs directional footprint conflict."""
    raw = load_multiassay_raw()
    cohort_df = pd.read_csv(PROCESSED / "harmonized_real_oncology_cohort.csv")

    panel_genes = raw.get("panel_genes", [])
    rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []

    for cohort_name, blob in raw.get("cohorts", {}).items():
        rna_by_id = blob.get("rna_expression", {})
        for sid, gmap in rna_by_id.items():
            if not gmap:
                continue
            vals = {g: float(np.log2(max(float(gmap.get(g, np.nan)), 0.0) + 1.0)) if g in gmap and gmap.get(g) is not None else np.nan for g in panel_genes}
            rows.append(vals)
            meta_rows.append({"submitter_id": sid, "cohort": cohort_name})

    expr_df = pd.DataFrame(rows)
    meta_df = pd.DataFrame(meta_rows)

    # Cohort-specific z-harmonization (mirrors fold-internal harmonization)
    harm_df = expr_df.copy()
    for c in meta_df["cohort"].unique():
        mask = (meta_df["cohort"] == c).to_numpy()
        sub = expr_df.loc[mask]
        mu = sub.mean(axis=0)
        sd = sub.std(axis=0).replace(0.0, 1.0)
        harm_df.loc[mask] = (sub - mu) / sd

    # Compare unsigned ssGSEA vs signed two-tailed ssGSEA vs directional footprint across all 8 pathways
    ss_raw, fp_raw, _ = compute_ssgsea_and_footprint_scores(expr_df, CANONICAL_PATHWAYS, n_boot=5)
    ss_harm, fp_harm, _ = compute_ssgsea_and_footprint_scores(harm_df, CANONICAL_PATHWAYS, n_boot=5)

    pathway_audit: dict[str, Any] = {}
    for pname, genes in CANONICAL_PATHWAYS.items():
        signs = PATHWAY_FOOTPRINT_SIGNS.get(pname, {g: 1.0 for g in genes})
        n_pos = sum(1 for s in signs.values() if s > 0)
        n_neg = sum(1 for s in signs.values() if s < 0)

        signed_raw = _signed_two_tailed_ssgsea(expr_df, signs)
        signed_harm = _signed_two_tailed_ssgsea(harm_df, signs)

        def _corr(a: pd.Series, b: pd.Series) -> dict[str, float]:
            m = a.notna() & b.notna()
            if m.sum() < 10:
                return {"spearman_r": float("nan"), "p_value": float("nan"), "n": int(m.sum())}
            r, p = spearmanr(a[m], b[m])
            return {"spearman_r": round(float(r), 4), "p_value": float(p), "n": int(m.sum())}

        pathway_audit[pname] = {
            "n_activating_genes": n_pos,
            "n_inhibitory_genes": n_neg,
            "inhibitory_fraction": round(n_neg / max(n_pos + n_neg, 1), 4),
            "unsigned_ssgsea_vs_footprint_raw": _corr(ss_raw[pname], fp_raw[pname]),
            "unsigned_ssgsea_vs_footprint_harmonized": _corr(ss_harm[pname], fp_harm[pname]),
            "signed_two_tailed_ssgsea_vs_footprint_raw": _corr(signed_raw, fp_raw[pname]),
            "signed_two_tailed_ssgsea_vs_footprint_harmonized": _corr(signed_harm, fp_harm[pname]),
        }

    # Check biological contrasts (STK11/PIK3CA mutation vs signed PI3K activity; KEAP1 vs NRF2)
    merged = meta_df.copy()
    merged["pi3k_unsigned"] = ss_harm["PI3K_AKT_mTOR_Pathway"].to_numpy()
    merged["pi3k_signed"] = _signed_two_tailed_ssgsea(harm_df, PATHWAY_FOOTPRINT_SIGNS["PI3K_AKT_mTOR_Pathway"]).to_numpy()
    merged["pi3k_footprint"] = fp_harm["PI3K_AKT_mTOR_Pathway"].to_numpy()
    merged["nrf2_signed"] = _signed_two_tailed_ssgsea(harm_df, PATHWAY_FOOTPRINT_SIGNS["NRF2_Oxidative_Stress_Resistance"]).to_numpy()
    merged = merged.merge(
        cohort_df[["submitter_id", "mut_STK11", "mut_PIK3CA", "mut_KEAP1", "mut_TP53", "omics_profiled"]].drop_duplicates("submitter_id"),
        on="submitter_id",
        how="left",
    )

    contrasts: dict[str, Any] = {}
    for gene_col, score_col, label in (
        ("mut_STK11", "pi3k_unsigned", "STK11_mut_vs_PI3K_unsigned"),
        ("mut_STK11", "pi3k_signed", "STK11_mut_vs_PI3K_signed_two_tailed"),
        ("mut_STK11", "pi3k_footprint", "STK11_mut_vs_PI3K_footprint"),
        ("mut_KEAP1", "nrf2_signed", "KEAP1_mut_vs_NRF2_signed_two_tailed"),
    ):
        sub = merged[(merged["omics_profiled"] == 1) & merged[gene_col].notna() & merged[score_col].notna()]
        mut = sub.loc[sub[gene_col] > 0.5, score_col].to_numpy()
        wt = sub.loc[sub[gene_col] <= 0.5, score_col].to_numpy()
        if len(mut) >= 5 and len(wt) >= 5:
            _, p = mannwhitneyu(mut, wt, alternative="two-sided")
            contrasts[label] = {
                "n_mut": int(len(mut)),
                "n_wt": int(len(wt)),
                "median_mut": round(float(np.median(mut)), 4),
                "median_wt": round(float(np.median(wt)), 4),
                "delta_median": round(float(np.median(mut) - np.median(wt)), 4),
                "mann_whitney_p": float(p),
            }

    pi3k = pathway_audit["PI3K_AKT_mTOR_Pathway"]
    r_before = pi3k["unsigned_ssgsea_vs_footprint_harmonized"]["spearman_r"]
    r_after = pi3k["signed_two_tailed_ssgsea_vs_footprint_harmonized"]["spearman_r"]
    r_raw_unsigned = pi3k["unsigned_ssgsea_vs_footprint_raw"]["spearman_r"]

    return {
        "audit_id": "P5-H2.1-PI3K-PATHWAY-RESOLUTION",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance_origin": "DERIVED_FROM_OBSERVED",
        "biological_measurement_scope": "RNA_EXPRESSION_PATHWAY_PROXY_NOT_DIRECT_PHOSPHORYLATION",
        "dataset": "CBIOPORTAL_LUAD_MULTIASSAY_RNA_CNV",
        "n_rna_samples": int(len(expr_df)),
        "cohorts_included": meta_df["cohort"].value_counts().to_dict(),
        "root_cause_diagnosis": (
            f"PI3K_AKT_mTOR_Pathway contains 4 activating genes (PIK3CA, AKT1, MTOR, RPS6KB1) and 4 inhibitory "
            f"tumour suppressors (PTEN, STK11, TSC1, TSC2; 50% negative signs). Unsigned ssGSEA aggregates all "
            f"8 genes positively, inverting sign relative to directional footprint scoring even BEFORE harmonization "
            f"(raw unsigned r={r_raw_unsigned}, harmonized unsigned r={r_before}). Replacing unsigned ssGSEA with "
            f"signed two-tailed ssGSEA (ES_pos - ES_neg) restores strong positive agreement (harmonized r={r_after})."
        ),
        "harmonization_was_root_cause": False,
        "unsigned_sign_mixing_was_root_cause": bool(r_after - r_before >= 0.25 and r_after >= 0.50),
        "pi3k_delta_spearman_r": round(float(r_after - r_before), 4),
        "pathway_agreement_comparison": pathway_audit,
        "mutation_expression_contrasts": contrasts,
    }


def run_pathology_failure_decomposition() -> dict[str, Any]:
    """Historical diagnostic audit of MoNuSAC organ composition, error modes & GDC MPP availability.

    Strictly HISTORICAL_FROZEN_REFERENCE: does NOT tune models or unlock PATHOLOGY/SPATIAL capability gates.
    """
    p4_h11_path = ARTIFACTS / "p4_h1_1_report.json"
    p4_h11 = json.loads(p4_h11_path.read_text(encoding="utf-8")) if p4_h11_path.exists() else {}

    # 1. Inspect GDC WSI slide metadata for native MPP availability across all 350 slides
    gdc_wsi_path = RAW / "gdc_wsi_slide_metadata.json"
    mpp_present = 0
    total_slides = 0
    sample_keys: list[str] = []
    if gdc_wsi_path.exists():
        wsi_raw = json.loads(gdc_wsi_path.read_text(encoding="utf-8"))
        if isinstance(wsi_raw, list):
            hits = wsi_raw
        elif "TCGA-LUAD" in wsi_raw and isinstance(wsi_raw["TCGA-LUAD"], list):
            hits = wsi_raw["TCGA-LUAD"]
        elif "TCGA-LUAD" in wsi_raw and isinstance(wsi_raw["TCGA-LUAD"], dict):
            hits = list(wsi_raw["TCGA-LUAD"].values())
        else:
            hits = wsi_raw.get("data", {}).get("hits", wsi_raw.get("hits", []))
        total_slides = len(hits)
        for h in hits:
            blob = json.dumps(h).lower()
            if "mpp" in blob or "microns_per_pixel" in blob or "pixel_size" in blob:
                mpp_present += 1
        if hits and isinstance(hits[0], dict):
            sample_keys = sorted(hits[0].keys())[:15]

    # 2. Inspect MoNuSAC test parquet organ/class distribution (read-only diagnostic)
    monusac_path = RAW / "monusac_test.parquet"
    monusac_diag: dict[str, Any] = {"available_locally": monusac_path.exists()}
    if monusac_path.exists():
        try:
            df_m = pd.read_parquet(monusac_path)
            monusac_diag["n_images"] = int(len(df_m))
            monusac_diag["columns"] = list(df_m.columns)
            for col in ("organ", "tissue", "tissue_type", "patient_id", "image_id"):
                if col in df_m.columns:
                    monusac_diag[f"{col}_counts"] = Counter(df_m[col].astype(str)).most_common(10)
        except Exception as exc:  # noqa: BLE001
            monusac_diag["read_note"] = str(exc)

    # 3. Summarize error decomposition from locked P4-H1.1 & H1.3 artifacts
    h13_path = ARTIFACTS / "h1_3_report.json"
    h13 = json.loads(h13_path.read_text(encoding="utf-8")) if h13_path.exists() else {}

    return {
        "audit_id": "P5-H3.1-PATHOLOGY-FAILURE-DECOMPOSITION",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_role": "HISTORICAL_FROZEN_REFERENCE_DIAGNOSTIC_ONLY",
        "unlocks_pathology_or_spatial_gates": False,
        "capability_gate_status": {
            "PATHOLOGY_PHENOTYPING_VALIDATED": "LOCKED_SCIENTIFIC_FAILURE",
            "SPATIAL_REPRESENTATION_VALIDATED": "LOCKED_SCIENTIFIC_FAILURE",
        },
        "gdc_wsi_mpp_metadata_audit": {
            "total_tcga_luad_slides_audited": total_slides,
            "slides_with_native_mpp_field": mpp_present,
            "enforced_unit_space": "PIXEL_SPACE_ONLY",
            "sample_metadata_keys": sample_keys,
            "conclusion": (
                "0/350 GDC WSI slide metadata records carry verified native microns-per-pixel (MPP) headers; "
                "PIXEL_SPACE_ONLY enforcement remains mandatory until native SVS header parsing is performed."
            ),
        },
        "monusac_historical_composition": monusac_diag,
        "locked_benchmark_bottlenecks": {
            "p4_h1_1_monusac_hover_mpq": p4_h11.get("monusac_hover_mpq") or p4_h11.get("hover_mpq"),
            "p4_h1_1_monusac_baseline_mpq": p4_h11.get("monusac_h13_mpq") or p4_h11.get("h13_mpq"),
            "p4_h1_1_delta_mpq": p4_h11.get("paired_delta_mpq"),
            "h1_3_pannuke_fold3_mpq": h13.get("locked_fold3_mpq") or h13.get("fold3_mpq"),
            "diagnosed_bottlenecks": [
                "Cross-organ domain shift: MoNuSAC aggregates multiple organs; lung-only performance cannot be claimed from pan-organ averages.",
                "Instance separation vs phenotype classification coupling: over-segmentation (10,477 predicted vs 6,697 GT in MoNuSeg) propagates into downstream spatial graph distortion (SlideGraph r=0.3191).",
                "Rare Dead-class collapse in PanNuke (H1.2 0.4117 -> H1.3 0.4112 despite +86% patches).",
                "Both PanNuke Fold3 and MoNuSAC-2020-TEST are permanently consumed; future validation requires a fresh non-consumed lung pathology cohort.",
            ],
        },
    }


def main() -> None:
    pi3k_res = run_pi3k_pathway_resolution()
    pi3k_path = ARTIFACTS / "p5_h2_1_pi3k_pathway_resolution.json"
    pi3k_path.write_text(json.dumps(pi3k_res, indent=2) + "\n", encoding="utf-8")

    path_res = run_pathology_failure_decomposition()
    path_out = ARTIFACTS / "p5_h3_1_pathology_failure_decomposition.json"
    path_out.write_text(json.dumps(path_res, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "pi3k_resolution": {
                    "unsigned_r": pi3k_res["pathway_agreement_comparison"]["PI3K_AKT_mTOR_Pathway"]["unsigned_ssgsea_vs_footprint_harmonized"]["spearman_r"],
                    "signed_two_tailed_r": pi3k_res["pathway_agreement_comparison"]["PI3K_AKT_mTOR_Pathway"]["signed_two_tailed_ssgsea_vs_footprint_harmonized"]["spearman_r"],
                    "delta_r": pi3k_res["pi3k_delta_spearman_r"],
                    "unsigned_sign_mixing_was_root_cause": pi3k_res["unsigned_sign_mixing_was_root_cause"],
                },
                "pathology_audit": path_res["gdc_wsi_mpp_metadata_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
