"""ATHENA Engine II (Phase 2): Molecular and Pathway-Constrained Omics.

Maps the 20 sequenced LUAD somatic driver genes (from cBioPortal `luad_tcga_pan_can_atlas_2018`
and `luad_cptac_gdc`) onto 8 canonical Reactome/TCGA oncogenic signaling pathways.
Preserves explicit missingness (`NaN` / `None`) when a patient was not sequenced.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from athena_data import LUAD_DRIVER_GENES

CANONICAL_PATHWAYS: dict[str, list[str]] = {
    "RTK_RAS_MAPK_Signaling": ["EGFR", "KRAS", "BRAF", "ALK", "MET", "ERBB2", "NF1"],
    "PI3K_AKT_mTOR_Pathway": ["PIK3CA", "PTEN", "STK11", "EGFR", "ERBB2"],
    "TP53_DNA_Damage_Repair": ["TP53", "ATM", "RB1", "CDKN2A"],
    "NRF2_Oxidative_Stress_Resistance": ["KEAP1", "NFE2L2", "STK11"],
    "Cell_Cycle_Proliferation": ["RB1", "CDKN2A", "TP53", "KRAS"],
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


def compute_patient_pathway_activations(row: pd.Series | dict[str, Any]) -> dict[str, float] | None:
    """Compute fraction of altered driver genes per canonical pathway. Returns None if not profiled."""
    if int(row.get("omics_profiled", 0)) == 0:
        return None
    scores: dict[str, float] = {}
    for p_name, genes in CANONICAL_PATHWAYS.items():
        hits = 0
        for g in genes:
            val = row.get(f"mut_{g}")
            if val is not None and np.isfinite(val) and float(val) > 0.5:
                hits += 1
        scores[p_name] = round(float(hits / len(genes)), 4)
    return scores


def extract_omics_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gene_mutation_matrix [N, 20], pathway_matrix [N, 8], profiled_mask [N]).

    For non-profiled patients, features remain NaN (caller must mask or impute strictly inside CV fold).
    """
    gene_cols = [f"mut_{g}" for g in LUAD_DRIVER_GENES]
    mut_mat = df[gene_cols].to_numpy(dtype=np.float32)
    profiled = df["omics_profiled"].to_numpy(dtype=bool)

    mask = build_pathway_adjacency_matrix()
    gene_counts = np.maximum(1.0, mask.sum(axis=0, keepdims=True))
    pathway_mat = np.full((len(df), len(PATHWAY_NAMES)), np.nan, dtype=np.float32)
    if profiled.any():
        pathway_mat[profiled] = (mut_mat[profiled] @ mask) / gene_counts
    return mut_mat, pathway_mat, profiled


class PathwayConstrainedOmicsGNN(nn.Module):
    """Pathway-constrained hierarchical encoder mapping 20 genes -> 8 canonical pathway tokens."""

    def __init__(self, n_genes: int = 20, n_pathways: int = 8, token_dim: int = 16) -> None:
        super().__init__()
        mask_np = build_pathway_adjacency_matrix()
        self.register_buffer("pathway_mask", torch.tensor(mask_np, dtype=torch.float32))
        self.gene_weights = nn.Parameter(torch.randn(n_genes, n_pathways) * 0.1 + 0.5)
        self.pathway_token_proj = nn.Linear(2, token_dim)
        self.norm = nn.LayerNorm(token_dim)
        self.act = nn.GELU()

    def forward(self, gene_x: torch.Tensor, raw_pathway_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masked_w = self.gene_weights * self.pathway_mask  # [20, 8]
        msg_pathway = torch.matmul(gene_x, masked_w)      # [B, 8]
        stacked = torch.stack([msg_pathway, raw_pathway_scores], dim=-1)  # [B, 8, 2]
        tokens = self.norm(self.act(self.pathway_token_proj(stacked)))
        return tokens, tokens.reshape(gene_x.size(0), -1)
