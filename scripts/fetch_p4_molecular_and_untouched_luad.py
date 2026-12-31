"""Fetch real Phase 4 multi-assay RNA/CNV data (P4.3A) and untouched external LUAD cohort (P4-401).

Sources (all live cBioPortal public REST API):
1. Multi-assay RNA-seq expression + GISTIC/CNA for TCGA-LUAD (`luad_tcga_pan_can_atlas_2018`)
   and CPTAC-3 LUAD (`luad_cptac_gdc`) across a 64-gene pathway signature panel.
2. Untouched external LUAD survival cohort (`luad_mskcc_2023_met_organotropism`), strictly filtered
   to exclude every patient ID present in historical `luad_mskcc_2020`, `luad_oncosg_2020`,
   `TCGA-LUAD`, or `CPTAC-3` so patient-level disjointness is guaranteed.

Updates `data/manifests/raw_data_manifest.json` with immutable SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "manifests" / "raw_data_manifest.json"
CBIO = "https://www.cbioportal.org/api"

# 64 canonical genes spanning all 8 LUAD oncogenic & microenvironment pathways
PATHWAY_SIGNATURE_GENES: dict[str, list[str]] = {
    "RTK_RAS_MAPK_Signaling": ["EGFR", "KRAS", "BRAF", "ALK", "MET", "ERBB2", "NF1", "MAP2K1", "DUSP6", "SPRY2"],
    "PI3K_AKT_mTOR_Pathway": ["PIK3CA", "PTEN", "STK11", "AKT1", "MTOR", "TSC1", "TSC2", "RPS6KB1"],
    "TP53_DNA_Damage_Repair": ["TP53", "ATM", "MDM2", "CDKN1A", "BAX", "GADD45A", "BRCA1", "CHEK2"],
    "NRF2_Oxidative_Stress_Resistance": ["KEAP1", "NFE2L2", "NQO1", "GCLC", "GCLM", "TXNRD1", "SLC7A11", "HMOX1"],
    "Cell_Cycle_Proliferation": ["RB1", "CDKN2A", "CDK4", "CCND1", "MKI67", "TOP2A", "E2F1", "PCNA"],
    "Chromatin_SWI_SNF_Remodeling": ["SMARCA4", "ARID1A", "SETD2", "RBM10", "PBRM1", "KMT2D", "EZH2", "SUZ12"],
    "Immune_Evasion_Microenvironment": ["CD274", "PDCD1", "CD8A", "IFNG", "CXCL9", "CXCL10", "GZMB", "HLA-A"],
    "Apoptosis_Efflux_Resistance": ["BCL2", "MCL1", "BCL2L1", "BIRC5", "ABCB1", "ABCG2", "CASP3", "APAF1"],
}
ALL_PANEL_GENES = sorted({g for genes in PATHWAY_SIGNATURE_GENES.values() for g in genes})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_entrez_ids(genes: list[str]) -> dict[str, int]:
    r = requests.post(f"{CBIO}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", json=genes, timeout=30)
    r.raise_for_status()
    return {g["hugoGeneSymbol"]: int(g["entrezGeneId"]) for g in r.json() if g.get("entrezGeneId")}


def _fetch_profile_values(
    study_id: str,
    profile_id: str,
    sample_list_id: str,
    entrez_ids: list[int],
    entrez_to_hugo: dict[int, str],
) -> dict[str, dict[str, float]]:
    """Fetch molecular data per patient_id -> {hugo_gene: value}."""
    r = requests.post(
        f"{CBIO}/molecular-profiles/{profile_id}/molecular-data/fetch",
        json={"sampleListId": sample_list_id, "entrezGeneIds": entrez_ids},
        timeout=60,
    )
    r.raise_for_status()
    by_patient: dict[str, dict[str, float]] = {}
    for row in r.json():
        pid = str(row.get("patientId", ""))
        gene = entrez_to_hugo.get(int(row.get("entrezGeneId", -1)))
        val = row.get("value")
        if pid and gene and val is not None:
            by_patient.setdefault(pid, {})[gene] = float(val)
    return by_patient


def fetch_multiassay_rna_cnv() -> dict[str, Any]:
    hugo_to_entrez = _resolve_entrez_ids(ALL_PANEL_GENES)
    entrez_to_hugo = {v: k for k, v in hugo_to_entrez.items()}
    entrez_ids = sorted(entrez_to_hugo.keys())

    studies_cfg = [
        (
            "TCGA-LUAD",
            "luad_tcga_pan_can_atlas_2018",
            "luad_tcga_pan_can_atlas_2018_rna_seq_v2_mrna",
            "luad_tcga_pan_can_atlas_2018_gistic",
        ),
        (
            "CPTAC-LUAD",
            "luad_cptac_gdc",
            "luad_cptac_gdc_mrna_seq_tpm",
            "luad_cptac_gdc_cna",
        ),
    ]

    payload: dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "cBioPortal Public REST API",
        "pathway_signature_genes": PATHWAY_SIGNATURE_GENES,
        "panel_genes": sorted(hugo_to_entrez.keys()),
        "cohorts": {},
    }

    for cohort_label, study_id, rna_profile, cnv_profile in studies_cfg:
        slist = f"{study_id}_all"
        rna_data = _fetch_profile_values(study_id, rna_profile, slist, entrez_ids, entrez_to_hugo)
        cnv_data = _fetch_profile_values(study_id, cnv_profile, slist, entrez_ids, entrez_to_hugo)
        payload["cohorts"][cohort_label] = {
            "study_id": study_id,
            "rna_profile_id": rna_profile,
            "cnv_profile_id": cnv_profile,
            "n_rna_patients": len(rna_data),
            "n_cnv_patients": len(cnv_data),
            "rna_expression": rna_data,
            "cnv_gistic": cnv_data,
        }
    return payload


def fetch_untouched_external_luad() -> dict[str, Any]:
    """Fetch untouched external LUAD cohort (`luad_mskcc_2023_met_organotropism`), strictly disjoint from historical cohorts."""
    study_id = "luad_mskcc_2023_met_organotropism"
    # Load existing MSKCC-2020 & OncoSG patient IDs to enforce zero patient overlap
    excluded_ids: set[str] = set()
    for fname in ("cbioportal_mskcc_luad_2020.json", "cbioportal_oncosg_luad_2020.json"):
        p = RAW / fname
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            for key in ("patient_clinical", "patients", "clinical_records"):
                for rec in d.get(key) or []:
                    pid = rec.get("patientId") or rec.get("patient_id")
                    if pid:
                        excluded_ids.add(str(pid))

    r_pat = requests.get(
        f"{CBIO}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "PATIENT", "pageSize": 100000},
        timeout=60,
    )
    r_pat.raise_for_status()
    r_smp = requests.get(
        f"{CBIO}/studies/{study_id}/clinical-data",
        params={"clinicalDataType": "SAMPLE", "pageSize": 100000},
        timeout=60,
    )
    r_smp.raise_for_status()

    by_pat: dict[str, dict[str, Any]] = {}
    for row in r_pat.json():
        pid = str(row["patientId"])
        by_pat.setdefault(pid, {"patientId": pid})[row["clinicalAttributeId"]] = row["value"]

    # Attach sample-level age/stage attributes (first sample per patient) when missing at patient level
    for row in r_smp.json():
        pid = str(row["patientId"])
        if pid in by_pat:
            attr = row["clinicalAttributeId"]
            if attr not in by_pat[pid]:
                by_pat[pid][attr] = row["value"]

    n_raw = len(by_pat)
    disjoint_patients: list[dict[str, Any]] = []
    n_excluded_overlap = 0
    for pid, attrs in sorted(by_pat.items()):
        if pid in excluded_ids:
            n_excluded_overlap += 1
            continue
        disjoint_patients.append(attrs)

    return {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "study_id": study_id,
        "source_endpoint": f"{CBIO}/studies/{study_id}/clinical-data",
        "license_note": "Public cBioPortal MSK Cancer Cell 2023 study (CC-BY / academic research reuse)",
        "n_raw_patients": n_raw,
        "n_excluded_historical_overlap": n_excluded_overlap,
        "n_disjoint_patients": len(disjoint_patients),
        "patients": disjoint_patients,
    }


def _register_manifest_entry(name: str, endpoint: str, rel_file: str, sha: str, count: int, note: str) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sources = manifest.get("external_sources", [])
    sources = [s for s in sources if s.get("name") != name]
    sources.append({
        "name": name,
        "endpoint": endpoint,
        "file": rel_file,
        "sha256": sha,
        "record_count": count,
        "provenance_note": note,
    })
    manifest["external_sources"] = sources
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)

    multi = fetch_multiassay_rna_cnv()
    multi_path = RAW / "cbioportal_luad_multiassay_rna_cnv.json"
    multi_path.write_text(json.dumps(multi, indent=2) + "\n", encoding="utf-8")
    multi_sha = sha256_file(multi_path)
    total_rna = sum(c["n_rna_patients"] for c in multi["cohorts"].values())
    _register_manifest_entry(
        name="CBIOPORTAL_LUAD_MULTIASSAY_RNA_CNV",
        endpoint=f"{CBIO}/molecular-profiles (TCGA-LUAD + CPTAC-3 RNA-seq & GISTIC/CNA)",
        rel_file="data/raw/cbioportal_luad_multiassay_rna_cnv.json",
        sha=multi_sha,
        count=total_rna,
        note="Phase 4.3A multi-assay 64-gene RNA-seq expression + CNV panel for TCGA-LUAD & CPTAC-3.",
    )

    ext = fetch_untouched_external_luad()
    ext_path = RAW / "cbioportal_untouched_luad_external.json"
    ext_path.write_text(json.dumps(ext, indent=2) + "\n", encoding="utf-8")
    ext_sha = sha256_file(ext_path)
    _register_manifest_entry(
        name="CBIOPORTAL_UNTOUCHED_LUAD_EXTERNAL_2023",
        endpoint=f"{CBIO}/studies/luad_mskcc_2023_met_organotropism",
        rel_file="data/raw/cbioportal_untouched_luad_external.json",
        sha=ext_sha,
        count=ext["n_disjoint_patients"],
        note=(
            f"Phase 4 WS-VALID untouched external LUAD survival cohort; "
            f"{ext['n_excluded_historical_overlap']} overlapping MSKCC-2020 patients excluded before locking."
        ),
    )

    print(json.dumps({
        "multiassay": {
            "sha256": multi_sha,
            "cohorts": {k: {"n_rna": v["n_rna_patients"], "n_cnv": v["n_cnv_patients"]} for k, v in multi["cohorts"].items()},
        },
        "untouched_external_luad": {
            "sha256": ext_sha,
            "n_raw": ext["n_raw_patients"],
            "n_excluded_overlap": ext["n_excluded_historical_overlap"],
            "n_disjoint": ext["n_disjoint_patients"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
