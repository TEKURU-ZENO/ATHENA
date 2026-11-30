"""ATHENA Knowledge Graph Engine: PrimeKG / TxGNN-Grounded Biomedical Substrate.

Connects patient somatic mutations -> genes -> proteins -> canonical pathways ->
targeted drugs & synthetic lethal vulnerabilities -> observed evidence provenance.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from athena_omics import CANONICAL_PATHWAYS, compute_patient_pathway_activations

# Curated PrimeKG / OncoKB / CIViC grounded gene -> protein -> drug target -> resistance database
BIOMEDICAL_KNOWLEDGE_SUBSTRATE: dict[str, dict[str, Any]] = {
    "EGFR": {
        "protein": "Epidermal Growth Factor Receptor (ErbB1)",
        "pathways": ["RTK_RAS_MAPK_Signaling", "PI3K_AKT_mTOR_Pathway"],
        "targeted_therapies": ["Osimertinib", "Erlotinib", "Gefitinib", "Afatinib"],
        "resistance_mechanism": "T790M/C797S secondary mutation or MET amplification bypass",
        "baseline_resistance_prior": 0.08,
        "drug_sensitivity_boost": 1.35,
    },
    "KRAS": {
        "protein": "GTPase KRas (G12C / G12D / G12V)",
        "pathways": ["RTK_RAS_MAPK_Signaling", "Cell_Cycle_Proliferation"],
        "targeted_therapies": ["Sotorasib", "Adagrasib", "Trametinib (MEK)"],
        "resistance_mechanism": "Adaptive RTK feedback reactivation and EMT transition",
        "baseline_resistance_prior": 0.19,
        "drug_sensitivity_boost": 0.92,
    },
    "TP53": {
        "protein": "Cellular Tumor Antigen p53",
        "pathways": ["TP53_DNA_Damage_Repair", "Apoptosis_Efflux_Resistance"],
        "targeted_therapies": ["Cisplatin/Carboplatin + Pemetrexed", "WEE1 Inhibitor (Adavosertib)"],
        "resistance_mechanism": "Impaired DNA-damage apoptosis and chromosomal instability clonal escape",
        "baseline_resistance_prior": 0.22,
        "drug_sensitivity_boost": 0.85,
    },
    "STK11": {
        "protein": "Serine/Threonine-Protein Kinase LKB1",
        "pathways": ["PI3K_AKT_mTOR_Pathway", "Immune_Evasion_Microenvironment"],
        "targeted_therapies": ["mTOR/AMPK metabolic modulators", "Platinum doublet"],
        "resistance_mechanism": "Cold tumor microenvironment (TIL exclusion) and PD-1/PD-L1 resistance",
        "baseline_resistance_prior": 0.27,
        "drug_sensitivity_boost": 0.78,
    },
    "KEAP1": {
        "protein": "Kelch-like ECH-Associated Protein 1",
        "pathways": ["NRF2_Oxidative_Stress_Resistance", "Apoptosis_Efflux_Resistance"],
        "targeted_therapies": ["Glutaminase Inhibitor (Telaglenastat)", "Adaptive Metronomic Taxane"],
        "resistance_mechanism": "Constitutive NRF2 antioxidant activation & ROS detoxification efflux",
        "baseline_resistance_prior": 0.31,
        "drug_sensitivity_boost": 0.74,
    },
    "ALK": {
        "protein": "ALK Tyrosine Kinase Receptor (EML4-ALK)",
        "pathways": ["RTK_RAS_MAPK_Signaling"],
        "targeted_therapies": ["Alectinib", "Lorlatinib", "Brigatinib"],
        "resistance_mechanism": "Solvent-front G1202R mutation or bypass signaling",
        "baseline_resistance_prior": 0.07,
        "drug_sensitivity_boost": 1.40,
    },
    "BRAF": {
        "protein": "Serine/Threonine-Protein Kinase B-raf (V600E)",
        "pathways": ["RTK_RAS_MAPK_Signaling"],
        "targeted_therapies": ["Dabrafenib + Trametinib"],
        "resistance_mechanism": "MAPK reactivation via CRAF dimerization",
        "baseline_resistance_prior": 0.12,
        "drug_sensitivity_boost": 1.18,
    },
    "PIK3CA": {
        "protein": "PI3-Kinase Catalytic Subunit Alpha",
        "pathways": ["PI3K_AKT_mTOR_Pathway", "Apoptosis_Efflux_Resistance"],
        "targeted_therapies": ["Alpelisib", "Everolimus"],
        "resistance_mechanism": "Downstream AKT/mTOR survival signaling",
        "baseline_resistance_prior": 0.16,
        "drug_sensitivity_boost": 0.95,
    },
    "MET": {
        "protein": "Hepatocyte Growth Factor Receptor (c-MET)",
        "pathways": ["RTK_RAS_MAPK_Signaling", "Immune_Evasion_Microenvironment"],
        "targeted_therapies": ["Capmatinib", "Tepotinib"],
        "resistance_mechanism": "Exon 14 skipping amplification and invasive stromal remodeling",
        "baseline_resistance_prior": 0.14,
        "drug_sensitivity_boost": 1.15,
    },
    "SMARCA4": {
        "protein": "SWI/SNF Chromatin Remodeling ATPase BRG1",
        "pathways": ["Chromatin_SWI_SNF_Remodeling"],
        "targeted_therapies": ["EZH2 Inhibitor (Tazemetostat)", "CDK4/6 Inhibitor"],
        "resistance_mechanism": "Epigenetic plasticity and dedifferentiation",
        "baseline_resistance_prior": 0.25,
        "drug_sensitivity_boost": 0.80,
    },
}


def build_patient_knowledge_graph(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Construct an interactive, patient-specific PrimeKG / TxGNN biomedical knowledge subgraph."""
    p_key = str(row.get("patient_key", "ATH-PAT-001"))
    sub_id = str(row.get("submitter_id", "PAT-001"))
    mut_csv = str(row.get("driver_mutations_csv", ""))
    muts = [m.strip() for m in mut_csv.split(",") if m.strip()]
    pathways = compute_patient_pathway_activations(row)

    nodes: list[dict[str, Any]] = [
        {
            "id": p_key,
            "label": sub_id,
            "type": "Patient",
            "confidence": 1.0,
            "details": f"Cohort: {row.get('cohort')} | Stage: {row.get('stage_label')}",
        }
    ]
    edges: list[dict[str, Any]] = []
    added_nodes = {p_key}

    # Add pathway nodes
    for p_name, p_score in pathways.items():
        p_id = f"PATH::{p_name}"
        if p_id not in added_nodes:
            nodes.append({
                "id": p_id,
                "label": p_name.replace("_", " "),
                "type": "Pathway",
                "activation": p_score,
                "confidence": 0.94,
                "details": f"Pathway Activation Score: {p_score:.2f}",
            })
            added_nodes.add(p_id)

    # Add detected mutations -> genes -> proteins -> pathways -> drug targets
    active_genes = muts if muts else ["KRAS", "TP53"]
    for gene in active_genes:
        g_id = f"GENE::{gene}"
        info = BIOMEDICAL_KNOWLEDGE_SUBSTRATE.get(
            gene,
            {
                "protein": f"{gene} Encoded Protein",
                "pathways": ["Cell_Cycle_Proliferation"],
                "targeted_therapies": ["Standard Platinum Chemotherapy"],
                "resistance_mechanism": "Clonal selection under cytotoxic pressure",
                "baseline_resistance_prior": 0.15,
            },
        )
        if g_id not in added_nodes:
            nodes.append({
                "id": g_id,
                "label": gene,
                "type": "Gene_Mutation",
                "confidence": 0.98,
                "details": f"Protein: {info['protein']} | Resistance Mechanism: {info['resistance_mechanism']}",
            })
            added_nodes.add(g_id)
        edges.append({"source": p_key, "target": g_id, "relation": "HARBORS_SOMATIC_MUTATION"})

        for p_name in info["pathways"]:
            p_id = f"PATH::{p_name}"
            if p_id in added_nodes:
                edges.append({"source": g_id, "target": p_id, "relation": "PERTURBS_SIGNALING_CIRCUIT"})

        for drug in info["targeted_therapies"][:2]:
            d_id = f"DRUG::{drug}"
            if d_id not in added_nodes:
                nodes.append({
                    "id": d_id,
                    "label": drug,
                    "type": "Intervention_Target",
                    "confidence": 0.91,
                    "details": f"Targets {gene} ({info['protein']})",
                })
                added_nodes.add(d_id)
            edges.append({"source": d_id, "target": g_id, "relation": "INHIBITS_TARGET"})

    return {
        "patient_key": p_key,
        "submitter_id": sub_id,
        "nodes": nodes,
        "edges": edges,
        "pathway_activations": pathways,
    }
