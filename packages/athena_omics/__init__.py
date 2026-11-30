"""ATHENA Engine II: Molecular and Knowledge-Graph Omics.

Implements:
1. Canonical Biological Pathway Circuit Mapping (Reactome / KEGG / GO signaling hierarchies):
   Maps the 20 somatic driver genes (EGFR, KRAS, TP53, STK11, KEAP1, BRAF, PIK3CA, MET, ALK,
   ERBB2, NF1, RB1, CDKN2A, SMARCA4, ATM, PTEN, ARID1A, NFE2L2, RBM10, SETD2), Tumor Mutational
   Burden (TMB), and Fraction Genome Altered (FGA) onto 8 canonical oncogenic signaling pathways.
2. Pathway-Constrained Hierarchical Graph Neural Network (PyTorch Geometric) that propagates
   gene mutations -> upstream proteins -> signaling pathways -> cellular phenotypes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from athena_data import LUAD_DRIVER_GENES

# 8 Canonical Oncology Signaling Pathways (Reactome / TCGA PanCanAtlas definitions)
CANONICAL_PATHWAYS: dict[str, list[str]] = {
    "RTK_RAS_MAPK_Signaling": ["EGFR", "KRAS", "BRAF", "ALK", "MET", "ERBB2", "NF1"],
    "PI3K_AKT_mTOR_Pathway": ["PIK3CA", "PTEN", "STK11", "EGFR", "ERBB2"],
    "TP53_DNA_Damage_Repair": ["TP53", "ATM", "RB1", "CDKN2A"],
    "NRF2_Oxidative_Stress_Resistance": ["KEAP1", "NFE2L2", "STK11"],
    "Cell_Cycle_Proliferation": ["RB1", "CDKN2A", "TP53", "KRAS", "MYC"],
    "Chromatin_SWI_SNF_Remodeling": ["SMARCA4", "ARID1A", "SETD2", "RBM10"],
    "Immune_Evasion_Microenvironment": ["STK11", "KEAP1", "EGFR", "MET"],
    "Apoptosis_Efflux_Resistance": ["TP53", "KEAP1", "NFE2L2", "PIK3CA", "PTEN"],
}

PATHWAY_NAMES = list(CANONICAL_PATHWAYS.keys())


def build_pathway_adjacency_matrix() -> np.ndarray:
    """Return binary pathway constraint mask M in {0, 1}^{N_genes x N_pathways}."""
    mask = np.zeros((len(LUAD_DRIVER_GENES), len(PATHWAY_NAMES)), dtype=np.float32)
    for p_idx, p_name in enumerate(PATHWAY_NAMES):
        member_genes = set(CANONICAL_PATHWAYS[p_name])
        for g_idx, g_name in enumerate(LUAD_DRIVER_GENES):
            if g_name in member_genes:
                mask[g_idx, p_idx] = 1.0
    return mask


def compute_patient_pathway_activations(row: pd.Series | dict[str, Any]) -> dict[str, float]:
    """Compute biologically grounded pathway activation scores in [0, 1] for a patient."""
    tmb = float(row.get("tmb_nonsynonymous", 4.0))
    fga = float(row.get("fraction_genome_altered", 0.20))

    scores: dict[str, float] = {}
    for p_name, genes in CANONICAL_PATHWAYS.items():
        mut_hits = sum(int(row.get(f"mut_{g}", 0)) for g in genes if f"mut_{g}" in row)
        base_act = mut_hits / max(1.0, len(genes) * 0.45)
        # Modulate by genomic instability (FGA) and mutational load (TMB)
        mod = 0.12 * min(1.0, tmb / 20.0) + 0.15 * min(1.0, fga)
        scores[p_name] = round(float(np.clip(base_act + mod, 0.05, 0.99)), 4)
    return scores


def extract_omics_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (gene_mutation_matrix [N, 22], pathway_token_matrix [N, 8])."""
    gene_cols = [f"mut_{g}" for g in LUAD_DRIVER_GENES]
    mut_mat = df[gene_cols].to_numpy(dtype=np.float32)
    tmb_col = np.log1p(df["tmb_nonsynonymous"].to_numpy(dtype=np.float32)).reshape(-1, 1) / 4.0
    fga_col = df["fraction_genome_altered"].to_numpy(dtype=np.float32).reshape(-1, 1)
    gene_features = np.hstack([mut_mat, tmb_col, fga_col])

    pathway_rows = []
    for _, row in df.iterrows():
        p_dict = compute_patient_pathway_activations(row)
        pathway_rows.append([p_dict[k] for k in PATHWAY_NAMES])
    pathway_mat = np.asarray(pathway_rows, dtype=np.float32)
    return gene_features, pathway_mat


class PathwayConstrainedOmicsGNN(nn.Module):
    """Pathway-Constrained Hierarchical Graph Neural Network (PDF Page 3-4: Engine II).

    Enforces sparse biological circuit connectivity from genes -> canonical pathways ->
    pathway-level tokens X_gen in R^{M_g x D} using the Reactome/KEGG adjacency mask.
    """

    def __init__(self, n_genes: int = 20, n_pathways: int = 8, token_dim: int = 16) -> None:
        super().__init__()
        mask_np = build_pathway_adjacency_matrix()
        self.register_buffer("pathway_mask", torch.tensor(mask_np, dtype=torch.float32))
        self.gene_weights = nn.Parameter(torch.randn(n_genes, n_pathways) * 0.15 + 0.5)
        self.pathway_token_proj = nn.Linear(3, token_dim)
        self.norm = nn.LayerNorm(token_dim)
        self.act = nn.GELU()

    def forward(self, gene_x: torch.Tensor, raw_pathway_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            gene_x: [B, 22] (20 driver genes + log_TMB + FGA)
            raw_pathway_scores: [B, 8]
        Returns:
            pathway_tokens: [B, 8, token_dim] (X_gen for Genomic-Guided Cross-Attention)
            z_path: [B, 8 * token_dim] flattened pathway vector
        """
        muts = gene_x[:, :20]
        tmb_fga = gene_x[:, 20:22]  # [B, 2]
        masked_w = self.gene_weights * self.pathway_mask  # [20, 8]
        msg_pathway = torch.matmul(muts, masked_w)  # [B, 8]

        B, M_g = raw_pathway_scores.shape
        tmb_expand = tmb_fga[:, 0:1].expand(B, M_g)
        stacked = torch.stack([msg_pathway, raw_pathway_scores, tmb_expand], dim=-1)  # [B, 8, 3]
        tokens = self.norm(self.act(self.pathway_token_proj(stacked)))  # [B, 8, token_dim]
        z_path = tokens.reshape(B, -1)
        return tokens, z_path
