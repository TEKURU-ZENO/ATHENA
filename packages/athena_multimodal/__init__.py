"""ATHENA Engine III: Multimodal Patient Fusion Architecture.

Implements:
1. Asymmetric Genomic-Guided Cross-Attention (PDF Page 5: Engine III):
   - Pathway-level genomic tokens X_gen in R^{M_g x D} act as semantic queries Q = X_gen W_Q
   - Histological / spatial morphology tokens H_WSI in R^{N_ctx x D} act as keys K = H_WSI W_K and values V = H_WSI W_V
   - E_fused = Softmax((Q K^T) / sqrt(d_k)) V + X_gen
2. Variable-Rate Masking (VRM) & Modality Dropout (p_drop in [0.1, 0.3]) for missing-modality robustness.
3. Paired WSI-Genomics InfoNCE Contrastive Alignment Loss:
   L_InfoNCE = -sum_i log( exp(<z_WSI^(i), z_gen^(i)> / tau) / sum_j exp(<z_WSI^(i), z_gen^(j)> / tau) )
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_clinical_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract standardized clinical covariate matrix x_clin [N, 8]."""
    age = (df["age_years"].to_numpy(dtype=np.float32) - 65.0) / 15.0
    gender = (df["gender"].astype(str).str.lower() == "male").to_numpy(dtype=np.float32)
    stage = df["stage_numeric"].to_numpy(dtype=np.float32) / 4.0
    t_stage = df["t_stage_num"].to_numpy(dtype=np.float32) / 4.0
    n_stage = df["n_stage_num"].to_numpy(dtype=np.float32) / 3.0
    pack_yrs = np.log1p(np.maximum(0.0, df["pack_years_smoked"].to_numpy(dtype=np.float32))) / 5.0
    chemo = df["has_chemotherapy"].to_numpy(dtype=np.float32)
    rad = df["has_radiation"].to_numpy(dtype=np.float32)
    return np.column_stack([age, gender, stage, t_stage, n_stage, pack_yrs, chemo, rad])


class GenomicGuidedCrossAttentionFusion(nn.Module):
    """Genomic-Guided Cross-Attention + Modality Dropout + InfoNCE Alignment + Amortized Parameter Head."""

    def __init__(
        self,
        clin_dim: int = 8,
        macro_vis_dim: int = 8,
        tme_vis_dim: int = 8,
        gene_dim: int = 22,
        n_pathways: int = 8,
        token_dim: int = 16,
        p_drop: float = 0.20,
        temperature: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_pathways = n_pathways
        self.token_dim = token_dim
        self.p_drop = p_drop
        self.temperature = temperature

        # Pathway token projection: maps 8 canonical pathways + gene signals -> [B, 8, token_dim]
        self.gene_to_pathway = nn.Linear(gene_dim, n_pathways * token_dim)
        self.pathway_score_proj = nn.Linear(n_pathways, n_pathways * token_dim)

        # Vision context token builder: maps macro radiomics + TME spatial graph -> [B, 8, token_dim]
        self.vis_token_proj = nn.Linear(macro_vis_dim + tme_vis_dim, 8 * token_dim)

        # Clinical encoder -> [B, token_dim]
        self.clin_encoder = nn.Sequential(
            nn.Linear(clin_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )

        # Cross-Attention matrices W_Q, W_K, W_V
        self.W_Q = nn.Linear(token_dim, token_dim, bias=False)
        self.W_K = nn.Linear(token_dim, token_dim, bias=False)
        self.W_V = nn.Linear(token_dim, token_dim, bias=False)
        self.layer_norm = nn.LayerNorm(token_dim)

        # Prediction heads:
        # 1. Survival hazard risk score + lower/upper trajectory quantile heads (for CQR)
        fused_flat_dim = n_pathways * token_dim + token_dim
        self.risk_head = nn.Sequential(
            nn.Linear(fused_flat_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Quantile regression head predicting [q_low (alpha/2), point_est, q_high (1-alpha/2)] for 90-day burden
        self.quantile_head = nn.Sequential(
            nn.Linear(fused_flat_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        # Amortized biophysical parameter inference head g_psi(S_t0) -> [r_S, r_R, alpha, beta, K, R_0]
        self.biophysical_head = nn.Sequential(
            nn.Linear(fused_flat_dim, 32),
            nn.GELU(),
            nn.Linear(32, 6),
        )

    def apply_modality_dropout(
        self,
        x_clin: torch.Tensor,
        x_vis: torch.Tensor,
        x_gen: torch.Tensor,
        force_mask: tuple[float, float, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Variable-Rate Masking (VRM) and Modality Dropout during training or robustness evaluation."""
        if force_mask is not None:
            m_clin, m_vis, m_gen = force_mask
            return x_clin * m_clin, x_vis * m_vis, x_gen * m_gen

        if not self.training or self.p_drop <= 0.0:
            return x_clin, x_vis, x_gen

        B = x_clin.size(0)
        device = x_clin.device
        # Drop single modalities with probability p_drop, ensuring at least one modality remains active
        keep_vis = (torch.rand(B, 1, device=device) >= self.p_drop).float()
        keep_gen = (torch.rand(B, 1, device=device) >= self.p_drop).float()
        # Prevent dropping both vision and genomics simultaneously
        both_dropped = (keep_vis == 0) & (keep_gen == 0)
        keep_vis = torch.where(both_dropped, torch.ones_like(keep_vis), keep_vis)
        return x_clin, x_vis * keep_vis, x_gen * keep_gen

    def compute_infonce_loss(self, z_wsi: torch.Tensor, z_gen: torch.Tensor) -> torch.Tensor:
        """Paired WSI-genomics InfoNCE contrastive alignment objective across matched patient minibatches."""
        z_wsi_norm = F.normalize(z_wsi, p=2, dim=-1)
        z_gen_norm = F.normalize(z_gen, p=2, dim=-1)
        logits = torch.matmul(z_wsi_norm, z_gen_norm.t()) / self.temperature
        labels = torch.arange(z_wsi.size(0), device=z_wsi.device)
        loss_i2g = F.cross_entropy(logits, labels)
        loss_g2i = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_i2g + loss_g2i)

    def forward(
        self,
        x_clin: torch.Tensor,
        x_macro_vis: torch.Tensor,
        x_tme_vis: torch.Tensor,
        x_gene: torch.Tensor,
        x_pathway: torch.Tensor,
        modality_mask: tuple[float, float, float] | None = None,
    ) -> dict[str, torch.Tensor]:
        B = x_clin.size(0)
        x_vis_concat = torch.cat([x_macro_vis, x_tme_vis], dim=-1)
        x_clin_m, x_vis_m, x_gene_m = self.apply_modality_dropout(x_clin, x_vis_concat, x_gene, modality_mask)
        if modality_mask is not None:
            x_pathway = x_pathway * modality_mask[2]

        # Construct pathway tokens X_gen in R^{B x M_g x D}
        X_gen = (
            self.gene_to_pathway(x_gene_m).view(B, self.n_pathways, self.token_dim)
            + self.pathway_score_proj(x_pathway).view(B, self.n_pathways, self.token_dim)
        )
        # Construct histology/spatial tokens H_WSI in R^{B x N_ctx x D}
        H_WSI = self.vis_token_proj(x_vis_m).view(B, 8, self.token_dim)

        # Genomic-Guided Cross-Attention: Q = X_gen W_Q, K = H_WSI W_K, V = H_WSI W_V
        Q = self.W_Q(X_gen)
        K = self.W_K(H_WSI)
        V = self.W_V(H_WSI)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.token_dim)
        attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, M_g, N_ctx]
        E_fused = self.layer_norm(torch.matmul(attn_weights, V) + X_gen)  # [B, M_g, D]

        z_clin = self.clin_encoder(x_clin_m)  # [B, D]
        z_wsi_pool = H_WSI.mean(dim=1)        # [B, D]
        z_gen_pool = X_gen.mean(dim=1)        # [B, D]

        z_patient = torch.cat([E_fused.reshape(B, -1), z_clin], dim=-1)  # [B, M_g*D + D]

        risk_score = self.risk_head(z_patient).squeeze(-1)
        raw_quantiles = self.quantile_head(z_patient)
        # Guarantee monotonic ordering q_low <= q_mid <= q_high around positive burden
        q_mid = F.softplus(raw_quantiles[:, 1]) + 0.15
        q_delta_lo = F.softplus(raw_quantiles[:, 0]) * 0.25 + 0.03
        q_delta_hi = F.softplus(raw_quantiles[:, 2]) * 0.25 + 0.03
        q_low = torch.clamp(q_mid - q_delta_lo, min=0.05)
        q_high = q_mid + q_delta_hi

        # Biophysical parameter estimation hat(theta)_bio = [r_S, r_R, alpha, beta, K, R_0]
        raw_bio = self.biophysical_head(z_patient)
        r_S = 0.030 + 0.028 * torch.sigmoid(raw_bio[:, 0])
        # Resistant clone incurs evolutionary fitness cost r_R < r_S in unperturbed environment
        r_R = r_S * (0.55 + 0.25 * torch.sigmoid(raw_bio[:, 1]))
        alpha = 0.45 + 0.45 * torch.sigmoid(raw_bio[:, 2])
        beta = 1.85 + 0.90 * torch.sigmoid(raw_bio[:, 3])
        K_cap = 55.0 + 65.0 * torch.sigmoid(raw_bio[:, 4])
        R0_frac = 0.015 + 0.38 * torch.sigmoid(raw_bio[:, 5])
        theta_bio = torch.stack([r_S, r_R, alpha, beta, K_cap, R0_frac], dim=-1)

        infonce_loss = self.compute_infonce_loss(z_wsi_pool, z_gen_pool) if B > 1 else torch.tensor(0.0, device=x_clin.device)

        return {
            "risk_score": risk_score,
            "q_low": q_low,
            "q_mid": q_mid,
            "q_high": q_high,
            "theta_bio": theta_bio,
            "attn_weights": attn_weights,
            "z_patient": z_patient,
            "z_wsi_pool": z_wsi_pool,
            "z_gen_pool": z_gen_pool,
            "z_clin": z_clin,
            "infonce_loss": infonce_loss,
        }
