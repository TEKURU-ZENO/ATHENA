"""ATHENA Engine III (Phase 2): Multimodal Patient Features & Genomic-Guided Cross-Attention.

Fixes Phase 1 issues:
- Clinical feature extraction preserves NaNs and includes explicit missingness indicator columns;
  mean-imputation and standardization MUST be fit strictly inside the training fold.
- GenomicGuidedCrossAttentionFusion operates on real WSI-derived cellular/spatial features
  (`athena_vision.PATHOLOGY_FEATURES`) + pathway-constrained omics (`athena_omics`) + clinical covariates,
  trained end-to-end with a Cox partial-likelihood survival loss + InfoNCE contrastive alignment
  and Variable-Rate Modality Dropout (no synthetic targets, no downstream target leakage).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from athena_vision import PATHOLOGY_FEATURES


def extract_raw_clinical_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Return raw clinical matrix with NaNs preserved and explicit binary missingness indicators."""
    age = df["age_years"].to_numpy(dtype=np.float64)
    stage = df["stage_numeric"].to_numpy(dtype=np.float64)
    pack_yrs = df["pack_years"].to_numpy(dtype=np.float64)

    sex_raw = df["sex"]
    sex_male = np.where(sex_raw.isna(), np.nan, (sex_raw.astype(str).str.lower() == "male").astype(np.float64))

    age_miss = np.isnan(age).astype(np.float64)
    stage_miss = np.isnan(stage).astype(np.float64)
    pky_miss = np.isnan(pack_yrs).astype(np.float64)
    sex_miss = np.isnan(sex_male).astype(np.float64)

    X = np.column_stack([age, sex_male, stage, pack_yrs, age_miss, stage_miss, pky_miss, sex_miss])
    names = ["age_years", "sex_male", "stage_numeric", "pack_years", "miss_age", "miss_stage", "miss_pack_years", "miss_sex"]
    return X, names


def extract_raw_wsi_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return real WSI nuclei + Delaunay spatial graph features (`wsi_<col>`), preserving NaNs if no tile."""
    cols = [f"wsi_{c}" for c in PATHOLOGY_FEATURES]
    return df[cols].to_numpy(dtype=np.float64)


class FoldImputerScaler:
    """Fits median/mean imputation and z-score standardization strictly on the training fold."""

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "FoldImputerScaler":
        X = np.asarray(X_train, dtype=np.float64)
        self.means_ = np.nanmean(X, axis=0)
        self.means_ = np.where(np.isfinite(self.means_), self.means_, 0.0)
        X_imp = np.where(np.isnan(X), self.means_, X)
        self.stds_ = np.std(X_imp, axis=0)
        self.stds_ = np.where(self.stds_ > 1e-6, self.stds_, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.means_ is not None and self.stds_ is not None
        X = np.asarray(X, dtype=np.float64)
        X_imp = np.where(np.isnan(X), self.means_, X)
        return ((X_imp - self.means_) / self.stds_).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def cox_partial_likelihood_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Negative Cox partial log-likelihood for right-censored survival data (Efron/Breslow)."""
    ev_mask = event > 0.5
    if ev_mask.sum() == 0:
        return torch.tensor(0.0, device=risk.device, requires_grad=True)
    # Sort descending by time so risk set for item i is 0..i
    order = torch.argsort(time, descending=True)
    r_s = risk[order]
    e_s = event[order]
    # Numerically stable logsumexp cumulative risk set
    max_r = torch.max(r_s)
    exp_r = torch.exp(r_s - max_r)
    cum_exp = torch.cumsum(exp_r, dim=0)
    log_risk_set = torch.log(cum_exp + 1e-8) + max_r
    uncensored_ll = (r_s - log_risk_set) * e_s
    return -torch.sum(uncensored_ll) / torch.clamp(e_s.sum(), min=1.0)


class GenomicGuidedCrossAttentionFusion(nn.Module):
    """Asymmetric Genomic-Guided Cross-Attention over real WSI spatial features + pathway omics + clinical."""

    def __init__(
        self,
        clin_dim: int = 8,
        vis_dim: int = 13,
        gene_dim: int = 20,
        n_pathways: int = 8,
        token_dim: int = 16,
        p_drop: float = 0.20,
        temperature: float = 0.20,
    ) -> None:
        super().__init__()
        self.n_pathways = n_pathways
        self.token_dim = token_dim
        self.p_drop = p_drop
        self.temperature = temperature

        self.gene_to_pathway = nn.Linear(gene_dim, n_pathways * token_dim)
        self.pathway_score_proj = nn.Linear(n_pathways, n_pathways * token_dim)
        self.vis_token_proj = nn.Linear(vis_dim, 4 * token_dim)
        self.clin_encoder = nn.Sequential(
            nn.Linear(clin_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
        )

        self.W_Q = nn.Linear(token_dim, token_dim, bias=False)
        self.W_K = nn.Linear(token_dim, token_dim, bias=False)
        self.W_V = nn.Linear(token_dim, token_dim, bias=False)
        self.layer_norm = nn.LayerNorm(token_dim)

        fused_dim = n_pathways * token_dim + token_dim
        self.risk_head = nn.Sequential(
            nn.Linear(fused_dim, 24),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(24, 1),
        )

    def forward(
        self,
        x_clin: torch.Tensor,
        x_vis: torch.Tensor,
        x_gene: torch.Tensor,
        x_pathway: torch.Tensor,
        modality_mask: tuple[float, float, float] | None = None,
    ) -> dict[str, torch.Tensor]:
        B = x_clin.size(0)
        if modality_mask is not None:
            x_clin = x_clin * modality_mask[0]
            x_vis = x_vis * modality_mask[1]
            x_gene = x_gene * modality_mask[2]
            x_pathway = x_pathway * modality_mask[2]
        elif self.training and self.p_drop > 0.0:
            keep_vis = (torch.rand(B, 1, device=x_clin.device) >= self.p_drop).float()
            keep_gen = (torch.rand(B, 1, device=x_clin.device) >= self.p_drop).float()
            both_off = (keep_vis == 0) & (keep_gen == 0)
            keep_vis = torch.where(both_off, torch.ones_like(keep_vis), keep_vis)
            x_vis = x_vis * keep_vis
            x_gene = x_gene * keep_gen
            x_pathway = x_pathway * keep_gen

        X_gen = (
            self.gene_to_pathway(x_gene).view(B, self.n_pathways, self.token_dim)
            + self.pathway_score_proj(x_pathway).view(B, self.n_pathways, self.token_dim)
        )
        H_WSI = self.vis_token_proj(x_vis).view(B, 4, self.token_dim)

        Q, K, V = self.W_Q(X_gen), self.W_K(H_WSI), self.W_V(H_WSI)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.token_dim)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        E_fused = self.layer_norm(torch.matmul(attn_weights, V) + X_gen)

        z_clin = self.clin_encoder(x_clin)
        z_patient = torch.cat([E_fused.reshape(B, -1), z_clin], dim=-1)
        risk = self.risk_head(z_patient).squeeze(-1)

        z_wsi = F.normalize(H_WSI.mean(dim=1), p=2, dim=-1)
        z_gen = F.normalize(X_gen.mean(dim=1), p=2, dim=-1)
        if B > 1:
            logits = torch.matmul(z_wsi, z_gen.t()) / self.temperature
            labels = torch.arange(B, device=x_clin.device)
            infonce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        else:
            infonce = torch.tensor(0.0, device=x_clin.device)

        return {
            "risk_score": risk,
            "attn_weights": attn_weights,
            "z_patient": z_patient,
            "infonce_loss": infonce,
        }
