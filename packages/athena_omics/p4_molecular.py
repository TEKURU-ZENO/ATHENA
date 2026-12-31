"""ATHENA Phase 4.3 (WS-MOL): Multi-Assay Molecular & Pathway Intelligence.

Implements:
- P4.3A / P4.3D: Multi-assay container (RNA-seq expression, somatic mutations, CNV) with explicit
  6-state `MolecularAssayStatus` missingness tracking (`NOT_MEASURED`, `BELOW_DETECTION`,
  `LOW_QUALITY_ASSAY`, `MISSING_DATA_ACCESS`, `PATIENT_ABSENT`, `INFERRED_PATHWAY_ACTIVITY`).
- P4.3B: Traceable single-sample GSEA (rank-weighted ssGSEA) + footprint pathway activity inference
  strictly separated from raw somatic mutation presence (mutations NEVER imply transcriptional
  pathway activity).
- Cross-cohort batch harmonization fit strictly inside training folds (zero held-out leakage).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

from athena_contracts import MolecularAssayRecord, MolecularAssayStatus, ProvenanceOrigin
from athena_omics import CANONICAL_PATHWAYS, PATHWAY_NAMES

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MULTIASSAY_PATH = RAW / "cbioportal_luad_multiassay_rna_cnv.json"

# Directional transcriptional footprint weights (+1 activation target, -1 repression target)
PATHWAY_FOOTPRINT_SIGNS: dict[str, dict[str, float]] = {
    "RTK_RAS_MAPK_Signaling": {"EGFR": 1.0, "KRAS": 1.0, "BRAF": 1.0, "MET": 1.0, "ERBB2": 1.0, "MAP2K1": 1.0, "DUSP6": 1.0, "SPRY2": 1.0, "NF1": -1.0},
    "PI3K_AKT_mTOR_Pathway": {"PIK3CA": 1.0, "AKT1": 1.0, "MTOR": 1.0, "RPS6KB1": 1.0, "PTEN": -1.0, "STK11": -1.0, "TSC1": -1.0, "TSC2": -1.0},
    "TP53_DNA_Damage_Repair": {"TP53": 1.0, "ATM": 1.0, "CDKN1A": 1.0, "BAX": 1.0, "GADD45A": 1.0, "BRCA1": 1.0, "CHEK2": 1.0, "MDM2": -1.0},
    "NRF2_Oxidative_Stress_Resistance": {"NFE2L2": 1.0, "NQO1": 1.0, "GCLC": 1.0, "GCLM": 1.0, "TXNRD1": 1.0, "SLC7A11": 1.0, "HMOX1": 1.0, "KEAP1": -1.0},
    "Cell_Cycle_Proliferation": {"CDK4": 1.0, "CCND1": 1.0, "MKI67": 1.0, "TOP2A": 1.0, "E2F1": 1.0, "PCNA": 1.0, "RB1": -1.0, "CDKN2A": -1.0},
    "Chromatin_SWI_SNF_Remodeling": {"SMARCA4": 1.0, "ARID1A": 1.0, "SETD2": 1.0, "RBM10": 1.0, "PBRM1": 1.0, "KMT2D": 1.0, "EZH2": -1.0, "SUZ12": -1.0},
    "Immune_Evasion_Microenvironment": {"CD274": 1.0, "PDCD1": 1.0, "CD8A": 1.0, "IFNG": 1.0, "CXCL9": 1.0, "CXCL10": 1.0, "GZMB": 1.0, "HLA-A": 1.0},
    "Apoptosis_Efflux_Resistance": {"BCL2": 1.0, "MCL1": 1.0, "BCL2L1": 1.0, "BIRC5": 1.0, "ABCB1": 1.0, "ABCG2": 1.0, "CASP3": -1.0, "APAF1": -1.0},
}


def load_multiassay_raw(path: Path | None = None) -> dict[str, Any]:
    target = path or MULTIASSAY_PATH
    if not target.exists():
        raise FileNotFoundError(f"Multi-assay molecular file not found: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def classify_rna_assay_status(
    raw_value: float | None,
    *,
    patient_rna_profiled: bool,
    assay_qc_pass: bool = True,
    access_restricted: bool = False,
) -> MolecularAssayStatus:
    """Map an RNA-seq gene readout onto the 6-state MolecularAssayStatus taxonomy (P4.3D)."""
    if access_restricted:
        return MolecularAssayStatus.MISSING_DATA_ACCESS
    if not patient_rna_profiled:
        return MolecularAssayStatus.NOT_MEASURED
    if not assay_qc_pass:
        return MolecularAssayStatus.LOW_QUALITY_ASSAY
    if raw_value is None or not np.isfinite(raw_value):
        return MolecularAssayStatus.NOT_MEASURED
    if float(raw_value) <= 1e-6:
        return MolecularAssayStatus.BELOW_DETECTION
    return MolecularAssayStatus.INFERRED_PATHWAY_ACTIVITY


def classify_mutation_status(
    mut_value: float | None,
    *,
    patient_sequenced: bool,
    access_restricted: bool = False,
) -> MolecularAssayStatus:
    """Explicitly separate NOT_MEASURED from PATIENT_ABSENT (confirmed wild-type on sequenced panel)."""
    if access_restricted:
        return MolecularAssayStatus.MISSING_DATA_ACCESS
    if not patient_sequenced or mut_value is None or not np.isfinite(mut_value):
        return MolecularAssayStatus.NOT_MEASURED
    return MolecularAssayStatus.PATIENT_ABSENT if float(mut_value) <= 0.5 else MolecularAssayStatus.INFERRED_PATHWAY_ACTIVITY


def build_multiassay_patient_records(
    submitter_id: str,
    cohort: str,
    clinical_row: dict[str, Any],
    multiassay_payload: dict[str, Any],
) -> dict[str, Any]:
    """Assemble typed multi-assay records + strictly separated pathway activity vs mutation state."""
    cohort_blob = multiassay_payload.get("cohorts", {}).get(cohort, {})
    rna_map = cohort_blob.get("rna_expression", {}).get(submitter_id)
    cnv_map = cohort_blob.get("cnv_gistic", {}).get(submitter_id)
    has_rna = rna_map is not None and len(rna_map) > 0
    has_cnv = cnv_map is not None and len(cnv_map) > 0
    has_mut = int(clinical_row.get("omics_profiled", 0)) == 1

    # QC check: flag low-quality RNA if > 40% of panel genes are zero/missing
    panel_genes: list[str] = multiassay_payload.get("panel_genes", [])
    rna_qc_pass = True
    if has_rna and panel_genes:
        nonzero = sum(1 for g in panel_genes if float(rna_map.get(g, 0.0)) > 1e-6)
        rna_qc_pass = (nonzero / len(panel_genes)) >= 0.60

    records: list[MolecularAssayRecord] = []
    for g in panel_genes:
        raw_rna = rna_map.get(g) if has_rna else None
        st = classify_rna_assay_status(raw_rna, patient_rna_profiled=has_rna, assay_qc_pass=rna_qc_pass)
        val_log = float(np.log2(max(float(raw_rna), 0.0) + 1.0)) if (raw_rna is not None and np.isfinite(raw_rna)) else None
        records.append(
            MolecularAssayRecord(
                gene_or_pathway=g,
                assay_type="rna_expression",
                value=val_log if (has_rna and rna_qc_pass) else None,
                status=st,
                origin=ProvenanceOrigin.OBSERVED_EXTERNAL,
                source_dataset="CBIOPORTAL_LUAD_MULTIASSAY_RNA_CNV",
                assay_metadata={"cohort": cohort, "qc_pass": rna_qc_pass},
            )
        )
        if has_cnv and g in cnv_map:
            records.append(
                MolecularAssayRecord(
                    gene_or_pathway=g,
                    assay_type="cnv",
                    value=float(cnv_map[g]),
                    status=MolecularAssayStatus.PATIENT_ABSENT if abs(float(cnv_map[g])) < 1e-6 else MolecularAssayStatus.INFERRED_PATHWAY_ACTIVITY,
                    origin=ProvenanceOrigin.OBSERVED_EXTERNAL,
                    source_dataset="CBIOPORTAL_LUAD_MULTIASSAY_RNA_CNV",
                )
            )

    # Strictly separate observed somatic mutation indicator from transcriptional pathway activity
    mut_burden_by_pathway: dict[str, float | None] = {}
    for pname, genes in CANONICAL_PATHWAYS.items():
        if not has_mut:
            mut_burden_by_pathway[pname] = None
        else:
            hits = sum(
                1 for g in genes
                if clinical_row.get(f"mut_{g}") is not None
                and np.isfinite(clinical_row.get(f"mut_{g}"))
                and float(clinical_row.get(f"mut_{g}")) > 0.5
            )
            mut_burden_by_pathway[pname] = float(hits / len(genes))

    return {
        "submitter_id": submitter_id,
        "cohort": cohort,
        "has_rna": has_rna and rna_qc_pass,
        "has_cnv": has_cnv,
        "has_mutations": has_mut,
        "rna_qc_pass": rna_qc_pass,
        "mutation_pathway_burden_observed": mut_burden_by_pathway,
        "assay_records": [r.model_dump(mode="json") for r in records],
    }


def compute_ssgsea_and_footprint_scores(
    expr_log2: pd.DataFrame,
    pathway_genes: dict[str, list[str]],
    *,
    alpha: float = 0.25,
    n_boot: int = 40,
    seed: int = 4301,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute traceable ssGSEA rank-enrichment, footprint pathway activity, and bootstrap SEs.

    Operates strictly on continuous expression rows; rows without RNA expression stay NaN
    (never imputed from mutation flags).
    """
    genes = list(expr_log2.columns)
    gene_idx = {g: i for i, g in enumerate(genes)}
    n_samples, n_genes = expr_log2.shape

    ssgsea_out = pd.DataFrame(np.nan, index=expr_log2.index, columns=list(pathway_genes.keys()), dtype=float)
    footprint_out = pd.DataFrame(np.nan, index=expr_log2.index, columns=list(pathway_genes.keys()), dtype=float)
    se_out = pd.DataFrame(np.nan, index=expr_log2.index, columns=list(pathway_genes.keys()), dtype=float)

    vals = expr_log2.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)

    # Cohort-level z-scores per gene computed ONLY across measured samples of this dataframe
    col_mean = np.nanmean(vals, axis=0)
    col_sd = np.nanstd(vals, axis=0)
    col_sd = np.where(col_sd > 1e-8, col_sd, 1.0)
    z_mat = (vals - col_mean) / col_sd

    for s_idx in range(n_samples):
        row = vals[s_idx]
        if not np.isfinite(row).any():
            continue
        valid_mask = np.isfinite(row)
        order = np.argsort(-np.where(valid_mask, row, -1e9))
        ranks = np.empty(n_genes, dtype=float)
        ranks[order] = np.arange(n_genes, 0, -1, dtype=float)

        for pname, pgenes in pathway_genes.items():
            in_set = np.array([g in pgenes for g in genes], dtype=bool) & valid_mask
            out_set = (~in_set) & valid_mask
            if in_set.sum() < 2 or out_set.sum() < 2:
                continue
            w_in = np.where(in_set, np.abs(ranks) ** alpha, 0.0)
            w_in_ord = w_in[order]
            out_ord = out_set[order].astype(float)
            cdf_in = np.cumsum(w_in_ord) / max(float(w_in_ord.sum()), 1e-12)
            cdf_out = np.cumsum(out_ord) / max(float(out_ord.sum()), 1e-12)
            es = float(np.sum(cdf_in - cdf_out) / max(int(valid_mask.sum()), 1))
            ssgsea_out.iloc[s_idx, ssgsea_out.columns.get_loc(pname)] = es

            # Directional footprint activity + gene-resampling bootstrap SE
            signs = PATHWAY_FOOTPRINT_SIGNS.get(pname, {})
            contrib = [
                float(signs.get(g, 1.0)) * float(z_mat[s_idx, gene_idx[g]])
                for g in pgenes
                if g in gene_idx and np.isfinite(z_mat[s_idx, gene_idx[g]])
            ]
            if contrib:
                c_arr = np.asarray(contrib, dtype=float)
                footprint_out.iloc[s_idx, footprint_out.columns.get_loc(pname)] = float(np.mean(c_arr))
                boot_idx = rng.integers(0, len(c_arr), size=(n_boot, len(c_arr)))
                se_out.iloc[s_idx, se_out.columns.get_loc(pname)] = float(np.std(c_arr[boot_idx].mean(axis=1)))

    return ssgsea_out, footprint_out, se_out


class FoldBatchHarmonizer:
    """Empirical-Bayes location/scale cohort harmonizer fit strictly on training folds."""

    def __init__(self) -> None:
        self.cohort_stats_: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.global_mean_: np.ndarray | None = None
        self.global_sd_: np.ndarray | None = None

    def fit(self, X: np.ndarray, cohorts: np.ndarray) -> "FoldBatchHarmonizer":
        self.global_mean_ = np.nanmean(X, axis=0)
        self.global_sd_ = np.where(np.nanstd(X, axis=0) > 1e-8, np.nanstd(X, axis=0), 1.0)
        self.cohort_stats_ = {}
        for c in sorted(set(cohorts)):
            sub = X[cohorts == c]
            if len(sub) < 3:
                continue
            mu = np.nanmean(sub, axis=0)
            sd = np.where(np.nanstd(sub, axis=0) > 1e-8, np.nanstd(sub, axis=0), 1.0)
            # Empirical Bayes shrinkage toward global mean/sd proportional to sample size
            w = float(len(sub) / (len(sub) + 10.0))
            mu_shrunk = w * mu + (1.0 - w) * self.global_mean_
            sd_shrunk = w * sd + (1.0 - w) * self.global_sd_
            self.cohort_stats_[str(c)] = (mu_shrunk, sd_shrunk)
        return self

    def transform(self, X: np.ndarray, cohorts: np.ndarray) -> np.ndarray:
        out = np.full_like(X, np.nan, dtype=float)
        for idx in range(len(X)):
            row = X[idx]
            if not np.isfinite(row).any():
                continue
            mu, sd = self.cohort_stats_.get(str(cohorts[idx]), (self.global_mean_, self.global_sd_))
            out[idx] = (row - mu) / sd
        return out


def evaluate_biological_preservation(
    expr_raw: pd.DataFrame,
    expr_harm: pd.DataFrame,
    cohort_df: pd.DataFrame,
    cohorts_np: np.ndarray,
) -> dict[str, Any]:
    """Audit whether batch harmonization preserves biological variation & known mutation-expression contrasts (Finding 4)."""
    # 1. Within-cohort variance retention (harmonization should remove between-cohort shift, not within-cohort signal)
    within_corrs: list[float] = []
    for coh in sorted(set(cohorts_np)):
        mask = cohorts_np == coh
        raw_sub = expr_raw.to_numpy(dtype=float)[mask]
        harm_sub = expr_harm.to_numpy(dtype=float)[mask]
        for j in range(raw_sub.shape[1]):
            ok = np.isfinite(raw_sub[:, j]) & np.isfinite(harm_sub[:, j])
            if ok.sum() >= 15 and np.std(raw_sub[ok, j]) > 1e-8 and np.std(harm_sub[ok, j]) > 1e-8:
                within_corrs.append(float(spearmanr(raw_sub[ok, j], harm_sub[ok, j]).statistic))

    # 2. Known LUAD mutation-to-transcriptional-target biological contrasts
    contrasts: dict[str, dict[str, Any]] = {}
    for mut_col, target_gene, expected_sign in (
        ("mut_KEAP1", "NQO1", 1),
        ("mut_KEAP1", "SLC7A11", 1),
        ("mut_TP53", "CDKN1A", -1),
    ):
        if mut_col not in cohort_df.columns or target_gene not in expr_raw.columns:
            continue
        m_vals = cohort_df[mut_col].to_numpy(dtype=float)
        r_vals = expr_raw[target_gene].to_numpy(dtype=float)
        h_vals = expr_harm[target_gene].to_numpy(dtype=float)
        ok = np.isfinite(m_vals) & np.isfinite(r_vals) & np.isfinite(h_vals)
        if ok.sum() < 20 or np.sum(m_vals[ok] > 0.5) < 5 or np.sum(m_vals[ok] <= 0.5) < 5:
            continue
        mut_mask = m_vals[ok] > 0.5
        raw_diff = float(r_vals[ok][mut_mask].mean() - r_vals[ok][~mut_mask].mean())
        harm_diff = float(h_vals[ok][mut_mask].mean() - h_vals[ok][~mut_mask].mean())
        direction_preserved = bool((raw_diff * harm_diff) > 0 and (harm_diff * expected_sign) > 0)
        contrasts[f"{mut_col}_vs_{target_gene}"] = {
            "expected_direction": "+" if expected_sign > 0 else "-",
            "raw_mean_shift": raw_diff,
            "harmonized_mean_shift": harm_diff,
            "direction_preserved": direction_preserved,
        }

    median_within_r = float(np.nanmedian(within_corrs)) if within_corrs else float("nan")
    return {
        "median_within_cohort_gene_spearman": median_within_r,
        "known_mutation_expression_contrasts": contrasts,
        "all_contrasts_direction_preserved": all(v["direction_preserved"] for v in contrasts.values()) if contrasts else False,
    }


def run_p4_h3_1_molecular_validation(multiassay_path: Path | None = None) -> dict[str, Any]:
    """Validate multi-assay missingness isolation, batch harmonization, and pathway separation (P4-H3.1)."""
    payload = load_multiassay_raw(multiassay_path)
    cohort_df = pd.read_csv(PROCESSED / "harmonized_real_oncology_cohort.csv")
    panel_genes: list[str] = payload["panel_genes"]
    pathway_genes: dict[str, list[str]] = payload["pathway_signature_genes"]

    # Build aligned expression matrix across ALL harmonized patients (unprofiled stay strictly NaN!)
    expr_rows: list[list[float]] = []
    cohorts_arr: list[str] = []
    has_rna_flags: list[bool] = []
    has_cnv_flags: list[bool] = []
    status_counts: dict[str, int] = {s.value: 0 for s in MolecularAssayStatus}

    for _, row in cohort_df.iterrows():
        sub = str(row["submitter_id"])
        coh = str(row["cohort"])
        c_blob = payload.get("cohorts", {}).get(coh, {})
        rna_map = c_blob.get("rna_expression", {}).get(sub)
        cnv_map = c_blob.get("cnv_gistic", {}).get(sub)
        has_rna = rna_map is not None and len(rna_map) > 0
        has_cnv = cnv_map is not None and len(cnv_map) > 0
        has_rna_flags.append(has_rna)
        has_cnv_flags.append(has_cnv)
        cohorts_arr.append(coh)

        vec: list[float] = []
        qc_ok = True
        if has_rna:
            nonzero = sum(1 for g in panel_genes if float(rna_map.get(g, 0.0)) > 1e-6)
            qc_ok = (nonzero / len(panel_genes)) >= 0.60
        for g in panel_genes:
            raw_v = rna_map.get(g) if has_rna else None
            st = classify_rna_assay_status(raw_v, patient_rna_profiled=has_rna, assay_qc_pass=qc_ok)
            status_counts[st.value] += 1
            if has_rna and qc_ok and raw_v is not None and np.isfinite(raw_v):
                vec.append(float(np.log2(max(float(raw_v), 0.0) + 1.0)))
            else:
                vec.append(float("nan"))
        expr_rows.append(vec)

    expr_df = pd.DataFrame(expr_rows, index=cohort_df["patient_key"], columns=panel_genes, dtype=float)
    cohorts_np = np.asarray(cohorts_arr)
    has_rna_np = np.asarray(has_rna_flags, dtype=bool)

    # 1. Missingness isolation check: zero unprofiled patients may receive non-NaN expression or pathway scores
    ssgsea_raw, footprint_raw, se_raw = compute_ssgsea_and_footprint_scores(expr_df, pathway_genes)
    unprofiled_expr_leaks = int(np.isfinite(expr_df.to_numpy()[~has_rna_np]).sum())
    unprofiled_pathway_leaks = int(np.isfinite(footprint_raw.to_numpy()[~has_rna_np]).sum())

    # 2. Cross-cohort batch shift (TCGA-LUAD vs CPTAC-LUAD) before vs after fold-internal harmonization
    X_raw = expr_df.to_numpy(dtype=float)
    tcga_mask = (cohorts_np == "TCGA-LUAD") & has_rna_np
    cptac_mask = (cohorts_np == "CPTAC-LUAD") & has_rna_np
    ks_before = [
        float(ks_2samp(X_raw[tcga_mask, j][np.isfinite(X_raw[tcga_mask, j])],
                       X_raw[cptac_mask, j][np.isfinite(X_raw[cptac_mask, j])]).statistic)
        for j in range(len(panel_genes))
    ]
    # 5-fold patient-level CV harmonization so every patient's transformed value is out-of-fold
    rng = np.random.default_rng(4302)
    perm = rng.permutation(len(cohort_df))
    X_harm_oof = np.full_like(X_raw, np.nan)
    for fold_idx in range(5):
        val_idx = perm[fold_idx::5]
        tr_mask = np.ones(len(cohort_df), dtype=bool)
        tr_mask[val_idx] = False
        harm = FoldBatchHarmonizer().fit(X_raw[tr_mask], cohorts_np[tr_mask])
        X_harm_oof[val_idx] = harm.transform(X_raw[val_idx], cohorts_np[val_idx])

    ks_after = [
        float(ks_2samp(X_harm_oof[tcga_mask, j][np.isfinite(X_harm_oof[tcga_mask, j])],
                       X_harm_oof[cptac_mask, j][np.isfinite(X_harm_oof[cptac_mask, j])]).statistic)
        for j in range(len(panel_genes))
    ]
    mean_ks_before = float(np.mean(ks_before))
    mean_ks_after = float(np.mean(ks_after))

    # 3. Pathway reproducibility (split-half gene correlation across footprint vs ssGSEA) &
    #    explicit empirical demonstration that mutation presence != transcriptional activity
    harm_df = pd.DataFrame(X_harm_oof, index=expr_df.index, columns=panel_genes)
    ssgsea_harm, footprint_harm, se_harm = compute_ssgsea_and_footprint_scores(harm_df, pathway_genes)

    method_agreements: dict[str, float] = {}
    mut_vs_expr_corr: dict[str, float | None] = {}
    for pname in PATHWAY_NAMES:
        a = ssgsea_harm[pname].to_numpy(dtype=float)
        b = footprint_harm[pname].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        method_agreements[pname] = float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() >= 10 else float("nan")

        # Compare observed somatic mutation burden against inferred RNA pathway activity
        genes_p = CANONICAL_PATHWAYS[pname]
        mut_cols = [f"mut_{g}" for g in genes_p if f"mut_{g}" in cohort_df.columns]
        mut_frac = cohort_df[mut_cols].mean(axis=1).to_numpy(dtype=float)
        ok_m = np.isfinite(b) & np.isfinite(mut_frac) & (cohort_df["omics_profiled"].to_numpy() == 1)
        mut_vs_expr_corr[pname] = (
            float(spearmanr(b[ok_m], mut_frac[ok_m]).statistic)
            if ok_m.sum() >= 10 and np.std(mut_frac[ok_m]) > 0
            else None
        )

    bio_preservation = evaluate_biological_preservation(expr_df, harm_df, cohort_df, cohorts_np)
    pathway_warnings = [
        f"{p}: negative/weak agreement (Spearman r = {r:.3f}) between rank-weighted ssGSEA and directional footprint; requires Phase 5 investigation."
        for p, r in method_agreements.items()
        if np.isfinite(r) and r < 0.20
    ]

    from athena_knowledge import build_typed_knowledge_graph
    kg = build_typed_knowledge_graph()
    kg_audit = kg.audit_provenance()

    c1_zero_leaks = (unprofiled_expr_leaks == 0 and unprofiled_pathway_leaks == 0)
    c2_batch_reduced = bool(mean_ks_after < mean_ks_before * 0.5)
    c3_kg_complete = bool(kg_audit["all_edges_provenance_verified"] and kg_audit["n_edges"] >= 30)
    c4_reproducible = bool(np.nanmedian(list(method_agreements.values())) >= 0.40)
    verdict = "PASSED" if (c1_zero_leaks and c2_batch_reduced and c3_kg_complete and c4_reproducible) else "FAILED"

    return {
        "stage": "4.3-P4-301-304",
        "hypothesis_id": "P4-H3.1",
        "n_harmonized_patients": int(len(cohort_df)),
        "n_patients_with_rna": int(has_rna_np.sum()),
        "n_patients_with_cnv": int(sum(has_cnv_flags)),
        "n_patients_tcga_rna": int(tcga_mask.sum()),
        "n_patients_cptac_rna": int(cptac_mask.sum()),
        "molecular_assay_status_counts": status_counts,
        "missingness_isolation": {
            "unprofiled_expression_leaks": unprofiled_expr_leaks,
            "unprofiled_pathway_leaks": unprofiled_pathway_leaks,
            "zero_imputation_leaks": c1_zero_leaks,
        },
        "batch_harmonization_oof": {
            "mean_ks_statistic_before": mean_ks_before,
            "mean_ks_statistic_after": mean_ks_after,
            "ks_reduction_pct": float(100.0 * (mean_ks_before - mean_ks_after) / max(mean_ks_before, 1e-8)),
        },
        "biological_preservation": bio_preservation,
        "pathway_method_spearman_agreement": method_agreements,
        "pathway_agreement_warnings": pathway_warnings,
        "mutation_vs_transcriptional_activity_spearman": mut_vs_expr_corr,
        "mean_pathway_bootstrap_se": {
            p: float(np.nanmean(se_harm[p].to_numpy(dtype=float))) for p in PATHWAY_NAMES
        },
        "knowledge_graph_audit": kg_audit,
        "acceptance_gate": {
            "criterion_1_zero_unprofiled_leaks": c1_zero_leaks,
            "criterion_2_oof_batch_ks_halved": c2_batch_reduced,
            "criterion_3_knowledge_graph_100pct_cited": c3_kg_complete,
            "criterion_4_pathway_method_agreement_ge_040": c4_reproducible,
            "verdict": verdict,
        },
        "verdict": verdict,
        "provenance_origins": ["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
    }
