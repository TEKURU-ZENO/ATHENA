"""ATHENA Knowledge Engine (Phase 2): OncoKB / Reactome Gene-Pathway-Drug Target Reference.

Connects observed somatic driver mutations -> proteins -> signaling pathways -> targeted agents.
Never fabricates mutations when a patient was not sequenced (`omics_profiled == 0`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from athena_omics import compute_patient_pathway_activations

BIOMEDICAL_KNOWLEDGE_SUBSTRATE: dict[str, dict[str, Any]] = {
    "EGFR": {
        "protein": "Epidermal Growth Factor Receptor (ErbB1)",
        "pathways": ["RTK_RAS_MAPK_Signaling", "PI3K_AKT_mTOR_Pathway"],
        "targeted_therapies": ["Osimertinib", "Erlotinib", "Gefitinib"],
        "resistance_mechanism": "T790M/C797S secondary mutation or MET amplification bypass",
    },
    "KRAS": {
        "protein": "GTPase KRas (G12C / G12D / G12V)",
        "pathways": ["RTK_RAS_MAPK_Signaling", "Cell_Cycle_Proliferation"],
        "targeted_therapies": ["Sotorasib", "Adagrasib", "Trametinib"],
        "resistance_mechanism": "Adaptive RTK feedback reactivation and EMT transition",
    },
    "TP53": {
        "protein": "Cellular Tumor Antigen p53",
        "pathways": ["TP53_DNA_Damage_Repair", "Apoptosis_Efflux_Resistance"],
        "targeted_therapies": ["Platinum doublet", "WEE1 Inhibitor"],
        "resistance_mechanism": "Impaired DNA-damage apoptosis and chromosomal instability",
    },
    "STK11": {
        "protein": "Serine/Threonine-Protein Kinase LKB1",
        "pathways": ["PI3K_AKT_mTOR_Pathway", "Immune_Evasion_Microenvironment"],
        "targeted_therapies": ["mTOR/AMPK metabolic modulators", "Platinum doublet"],
        "resistance_mechanism": "Cold tumor microenvironment (TIL exclusion) and checkpoint resistance",
    },
    "KEAP1": {
        "protein": "Kelch-like ECH-Associated Protein 1",
        "pathways": ["NRF2_Oxidative_Stress_Resistance", "Apoptosis_Efflux_Resistance"],
        "targeted_therapies": ["Glutaminase Inhibitor", "Metronomic Taxane"],
        "resistance_mechanism": "Constitutive NRF2 antioxidant activation & ROS efflux",
    },
    "ALK": {
        "protein": "ALK Tyrosine Kinase Receptor",
        "pathways": ["RTK_RAS_MAPK_Signaling"],
        "targeted_therapies": ["Alectinib", "Lorlatinib", "Brigatinib"],
        "resistance_mechanism": "Solvent-front G1202R mutation or bypass signaling",
    },
    "BRAF": {
        "protein": "Serine/Threonine-Protein Kinase B-raf",
        "pathways": ["RTK_RAS_MAPK_Signaling"],
        "targeted_therapies": ["Dabrafenib + Trametinib"],
        "resistance_mechanism": "MAPK reactivation via CRAF dimerization",
    },
    "PIK3CA": {
        "protein": "PI3-Kinase Catalytic Subunit Alpha",
        "pathways": ["PI3K_AKT_mTOR_Pathway", "Apoptosis_Efflux_Resistance"],
        "targeted_therapies": ["Alpelisib", "Everolimus"],
        "resistance_mechanism": "Downstream AKT/mTOR survival signaling",
    },
    "MET": {
        "protein": "Hepatocyte Growth Factor Receptor (c-MET)",
        "pathways": ["RTK_RAS_MAPK_Signaling", "Immune_Evasion_Microenvironment"],
        "targeted_therapies": ["Capmatinib", "Tepotinib"],
        "resistance_mechanism": "Exon 14 skipping amplification and stromal remodeling",
    },
    "SMARCA4": {
        "protein": "SWI/SNF Chromatin Remodeling ATPase BRG1",
        "pathways": ["Chromatin_SWI_SNF_Remodeling"],
        "targeted_therapies": ["EZH2 Inhibitor", "CDK4/6 Inhibitor"],
        "resistance_mechanism": "Epigenetic plasticity and dedifferentiation",
    },
}


def build_patient_knowledge_graph(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Construct patient-specific gene -> pathway -> drug target subgraph from observed mutations only."""
    p_key = str(row.get("patient_key", ""))
    sub_id = str(row.get("submitter_id", ""))
    profiled = int(row.get("omics_profiled", 0)) == 1
    raw_muts = row.get("driver_mutations_csv")
    muts: list[str] = []
    if profiled and raw_muts is not None and not (isinstance(raw_muts, float) and np.isnan(raw_muts)):
        muts = [m.strip() for m in str(raw_muts).split(",") if m.strip()]

    pathways = compute_patient_pathway_activations(row)

    nodes: list[dict[str, Any]] = [
        {
            "id": p_key,
            "label": sub_id,
            "type": "Patient",
            "details": f"Cohort: {row.get('cohort')} | Stage: {row.get('stage_label') or 'Missing'} | Omics Profiled: {profiled}",
        }
    ]
    edges: list[dict[str, Any]] = []
    added = {p_key}

    if pathways is not None:
        for p_name, p_score in pathways.items():
            p_id = f"PATH::{p_name}"
            nodes.append({
                "id": p_id,
                "label": p_name.replace("_", " "),
                "type": "Pathway",
                "activation": p_score,
                "details": f"Observed Altered Driver Fraction: {p_score:.2f}",
            })
            added.add(p_id)

    for gene in muts:
        g_id = f"GENE::{gene}"
        info = BIOMEDICAL_KNOWLEDGE_SUBSTRATE.get(
            gene,
            {
                "protein": f"{gene} Protein",
                "pathways": ["Cell_Cycle_Proliferation"],
                "targeted_therapies": [],
                "resistance_mechanism": "Somatic driver alteration",
            },
        )
        if g_id not in added:
            nodes.append({
                "id": g_id,
                "label": gene,
                "type": "Gene_Mutation",
                "details": f"Protein: {info['protein']} | Mechanism: {info['resistance_mechanism']}",
            })
            added.add(g_id)
        edges.append({"source": p_key, "target": g_id, "relation": "OBSERVED_SOMATIC_MUTATION"})

        for p_name in info["pathways"]:
            p_id = f"PATH::{p_name}"
            if p_id in added:
                edges.append({"source": g_id, "target": p_id, "relation": "PERTURBS_PATHWAY"})

        for drug in info["targeted_therapies"][:2]:
            d_id = f"DRUG::{drug}"
            if d_id not in added:
                nodes.append({
                    "id": d_id,
                    "label": drug,
                    "type": "Reference_Target_Therapy",
                    "details": f"Literature-curated target for {gene} (not a clinical recommendation)",
                })
                added.add(d_id)
            edges.append({"source": d_id, "target": g_id, "relation": "TARGETS_GENE"})

    return {
        "patient_key": p_key,
        "submitter_id": sub_id,
        "omics_profiled": profiled,
        "nodes": nodes,
        "edges": edges,
        "pathway_activations": pathways,
    }
