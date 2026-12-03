"""Stage 3.1B (H1.1): Leak-Free Stain Normalization, Deterministic Stain Augmentation & Reference Governance.

Implements:
  - P3-102A: Macenko (SVD angular percentiles in OD space) and Vahadane (sparse non-negative
             dictionary learning in OD space) stain normalizers with explicit failure recording.
  - P3-102B: Training-only reference template fitting (enforcing partition boundaries) and
             deterministic morphological-preserving H&E stain augmentation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from skimage.color import hed2rgb, rgb2hed

DEFAULT_OD_BETA = 0.15
MIN_FOREGROUND_OD_PIXELS = 200
CANONICAL_H_VEC = np.array([0.65, 0.70, 0.29], dtype=np.float64)
CANONICAL_E_VEC = np.array([0.07, 0.99, 0.11], dtype=np.float64)


def _canonical_he_order(w: np.ndarray) -> np.ndarray:
    """Order 3x2 unit-norm stain columns cleanly into [Hematoxylin, Eosin]."""
    w_norm = w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
    # Hematoxylin has higher R-absorption (index 0) relative to G/B pattern vs Eosin (strong G absorption).
    c0_h = float(np.dot(w_norm[:, 0], CANONICAL_H_VEC))
    c1_h = float(np.dot(w_norm[:, 1], CANONICAL_H_VEC))
    if c1_h > c0_h:
        return w_norm[:, [1, 0]]
    return w_norm


def _rgb_to_od(rgb: np.ndarray) -> np.ndarray:
    arr = np.clip(rgb[..., :3].astype(np.float64), 0.0, 255.0)
    return -np.log10((arr + 1.0) / 256.0)


def _od_to_rgb(od: np.ndarray) -> np.ndarray:
    arr = 256.0 * np.power(10.0, -np.clip(od, 0.0, 3.5)) - 1.0
    return np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8)


@dataclass
class ReferenceTemplate:
    """Training-derived stain reference matrix and target 99th-percentile concentrations."""

    method: str  # macenko | vahadane
    template_id: str
    stain_matrix: np.ndarray  # shape (3, 2), columns [H, E]
    max_concentrations: np.ndarray  # shape (2,), 99th percentile [H, E]
    source_patient_keys: list[str]
    source_tile_paths: list[str]
    template_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.template_sha256:
            payload = {
                "method": self.method,
                "template_id": self.template_id,
                "stain_matrix": np.round(self.stain_matrix, 6).tolist(),
                "max_concentrations": np.round(self.max_concentrations, 6).tolist(),
                "source_patient_keys": sorted(self.source_patient_keys),
            }
            self.template_sha256 = hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode("utf-8")
            ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "template_id": self.template_id,
            "stain_matrix": np.round(self.stain_matrix, 6).tolist(),
            "max_concentrations": np.round(self.max_concentrations, 6).tolist(),
            "n_source_patients": len(set(self.source_patient_keys)),
            "n_source_tiles": len(self.source_tile_paths),
            "template_sha256": self.template_sha256,
        }


@dataclass
class NormalizationResult:
    """Explicit outcome of single-tile stain preprocessing; failures are never silent."""

    image: np.ndarray
    method: str
    succeeded: bool
    failure_reason: str | None = None
    max_concentrations: np.ndarray | None = field(default=None)


def estimate_macenko_stain_matrix(
    rgb: np.ndarray,
    od_beta: float = DEFAULT_OD_BETA,
    alpha_pct: float = 1.0,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Estimate (W [3x2], maxC [2]) using Macenko (2009) SVD angular percentiles."""
    od = _rgb_to_od(rgb).reshape(-1, 3)
    od_fg = od[np.all(od > od_beta, axis=1)]
    if len(od_fg) < MIN_FOREGROUND_OD_PIXELS:
        return None, None, "EMPTY_OR_LOW_TISSUE"

    cov = np.cov(od_fg.T)
    if not np.all(np.isfinite(cov)):
        return None, None, "NON_FINITE_COVARIANCE"
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[-1] <= 1e-8 or eigvals[-2] <= 1e-8:
        return None, None, "DEGENERATE_OD_RANK"

    basis = eigvecs[:, [1, 2]]
    proj = od_fg @ basis
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    min_phi = float(np.percentile(phi, alpha_pct))
    max_phi = float(np.percentile(phi, 100.0 - alpha_pct))
    if abs(max_phi - min_phi) < np.deg2rad(10.0):
        return None, None, "COLLAPSED_STAIN_ANGLE_SPAN"

    v1 = basis @ np.array([np.cos(min_phi), np.sin(min_phi)])
    v2 = basis @ np.array([np.cos(max_phi), np.sin(max_phi)])
    if v1[0] < 0:
        v1 = -v1
    if v2[0] < 0:
        v2 = -v2
    W = _canonical_he_order(np.column_stack([v1, v2]))
    if np.linalg.matrix_rank(W) < 2 or abs(np.linalg.det(W.T @ W)) < 1e-6:
        return None, None, "SINGULAR_STAIN_MATRIX"

    conc, _, _, _ = np.linalg.lstsq(W, od_fg.T, rcond=None)
    max_c = np.percentile(conc, 99.0, axis=1)
    if not np.all(np.isfinite(max_c)) or np.any(max_c <= 1e-5):
        return None, None, "NON_FINITE_OR_COLLAPSED_CONCENTRATION"
    return W, max_c, None


def estimate_vahadane_stain_matrix(
    rgb: np.ndarray,
    od_beta: float = DEFAULT_OD_BETA,
    lambda_l1: float = 0.05,
    max_od_samples: int = 1024,
    n_iters: int = 25,
    seed: int = 42,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Estimate (W [3x2], maxC [2]) via unit-column sparse NMF alternating minimization (Vahadane 2016)."""
    od = _rgb_to_od(rgb).reshape(-1, 3)
    od_fg = od[np.all(od > od_beta, axis=1)]
    if len(od_fg) < MIN_FOREGROUND_OD_PIXELS:
        return None, None, "EMPTY_OR_LOW_TISSUE"

    rng = np.random.default_rng(seed)
    if len(od_fg) > max_od_samples:
        idx = rng.choice(len(od_fg), size=max_od_samples, replace=False)
        sample = od_fg[idx]
    else:
        sample = od_fg

    V = sample.T  # (3, M)
    W = np.column_stack([CANONICAL_H_VEC.copy(), CANONICAL_E_VEC.copy()])
    W /= np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-8)

    for _ in range(n_iters):
        WtV = W.T @ V
        WtW = W.T @ W
        Lh = float(np.linalg.norm(WtW, 2) + 1e-8)
        H = np.maximum(0.0, np.linalg.lstsq(W, V, rcond=None)[0])
        for _h in range(5):
            H = np.maximum(0.0, H - (WtW @ H - WtV + lambda_l1) / Lh)
        HHt = H @ H.T + 1e-8 * np.eye(2)
        VHt = V @ H.T
        Lw = float(np.linalg.norm(HHt, 2) + 1e-8)
        for _w in range(5):
            W = np.maximum(0.0, W - (W @ HHt - VHt) / Lw)
        norms = np.linalg.norm(W, axis=0, keepdims=True)
        if not np.all(np.isfinite(W)) or np.any(norms <= 1e-6):
            return None, None, "DEGENERATE_DICTIONARY"
        W = W / norms

    W = _canonical_he_order(W)
    cosine_sim = float(np.dot(W[:, 0], W[:, 1]))
    if abs(cosine_sim) > 0.985 or np.linalg.matrix_rank(W) < 2:
        return None, None, "COLLINEAR_STAIN_ATOMS"

    conc, _, _, _ = np.linalg.lstsq(W, od_fg.T, rcond=None)
    max_c = np.percentile(conc, 99.0, axis=1)
    if not np.all(np.isfinite(max_c)) or np.any(max_c <= 1e-5):
        return None, None, "NON_FINITE_OR_COLLAPSED_CONCENTRATION"
    return W, max_c, None


def _apply_stain_transform(rgb: np.ndarray, W_src: np.ndarray, max_c_src: np.ndarray, ref: ReferenceTemplate) -> np.ndarray | None:
    od_all = _rgb_to_od(rgb).reshape(-1, 3).T  # (3, N)
    conc, _, _, _ = np.linalg.lstsq(W_src, od_all, rcond=None)
    scale = ref.max_concentrations[:, None] / np.maximum(max_c_src[:, None], 1e-5)
    conc_norm = np.clip(conc * scale, 0.0, 5.0)
    od_norm = (ref.stain_matrix @ conc_norm).T.reshape(rgb[..., :3].shape)
    if not np.all(np.isfinite(od_norm)):
        return None
    return _od_to_rgb(od_norm)


def normalize_tile_macenko(
    rgb: np.ndarray,
    ref: ReferenceTemplate,
    od_beta: float = DEFAULT_OD_BETA,
) -> NormalizationResult:
    """Apply Macenko normalization to a single tile, returning explicit status on failure."""
    W_src, max_c, err = estimate_macenko_stain_matrix(rgb, od_beta=od_beta)
    if err is not None or W_src is None or max_c is None:
        return NormalizationResult(image=rgb[..., :3].copy(), method="macenko", succeeded=False, failure_reason=err)
    norm_img = _apply_stain_transform(rgb, W_src, max_c, ref)
    if norm_img is None:
        return NormalizationResult(image=rgb[..., :3].copy(), method="macenko", succeeded=False, failure_reason="RECONSTRUCTION_NON_FINITE")
    return NormalizationResult(image=norm_img, method="macenko", succeeded=True, failure_reason=None, max_concentrations=max_c)


def normalize_tile_vahadane(
    rgb: np.ndarray,
    ref: ReferenceTemplate,
    od_beta: float = DEFAULT_OD_BETA,
    lambda_l1: float = 0.05,
    seed: int = 42,
) -> NormalizationResult:
    """Apply Vahadane sparse NMF stain normalization with explicit failure reporting."""
    W_src, max_c, err = estimate_vahadane_stain_matrix(rgb, od_beta=od_beta, lambda_l1=lambda_l1, seed=seed)
    if err is not None or W_src is None or max_c is None:
        return NormalizationResult(image=rgb[..., :3].copy(), method="vahadane", succeeded=False, failure_reason=err)
    norm_img = _apply_stain_transform(rgb, W_src, max_c, ref)
    if norm_img is None:
        return NormalizationResult(image=rgb[..., :3].copy(), method="vahadane", succeeded=False, failure_reason="RECONSTRUCTION_NON_FINITE")
    return NormalizationResult(image=norm_img, method="vahadane", succeeded=True, failure_reason=None, max_concentrations=max_c)


def fit_training_reference_template(
    tile_items: list[dict[str, Any]],
    allowed_patient_keys: set[str],
    *,
    method: str,
    template_id: str,
    max_tiles: int = 36,
    seed: int = 42,
) -> ReferenceTemplate:
    """Fit a stain ReferenceTemplate strictly from allowed training-partition tiles.

    Raises PermissionError if any supplied tile belongs to validation or test partitions.
    """
    from PIL import Image
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for item in tile_items:
        pk = str(item["patient_key"])
        if pk not in allowed_patient_keys:
            raise PermissionError(
                f"Reference-template governance violation: patient '{pk}' is outside allowed training partition."
            )

    rng = np.random.default_rng(seed)
    chosen = list(tile_items)
    if len(chosen) > max_tiles:
        idx = sorted(rng.choice(len(chosen), size=max_tiles, replace=False).tolist())
        chosen = [chosen[i] for i in idx]

    w_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    used_pks: list[str] = []
    used_paths: list[str] = []

    estimator = estimate_macenko_stain_matrix if method == "macenko" else estimate_vahadane_stain_matrix
    for item in chosen:
        p = root / item["tile_path"]
        if not p.exists():
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        W, max_c, err = estimator(rgb)
        if err is None and W is not None and max_c is not None:
            w_list.append(W)
            c_list.append(max_c)
            used_pks.append(str(item["patient_key"]))
            used_paths.append(str(item["tile_path"]))

    if not w_list:
        raise ValueError(f"Failed to estimate any valid stain matrices for template '{template_id}' ({method}).")

    # Component-wise median across training tiles -> L2 normalize stain vectors
    W_med = np.median(np.stack(w_list, axis=0), axis=0)
    W_med = _canonical_he_order(W_med)
    C_med = np.median(np.stack(c_list, axis=0), axis=0)
    return ReferenceTemplate(
        method=method,
        template_id=template_id,
        stain_matrix=W_med,
        max_concentrations=C_med,
        source_patient_keys=used_pks,
        source_tile_paths=used_paths,
    )


def augment_stain_hed(
    rgb: np.ndarray,
    *,
    tile_key: str,
    aug_idx: int,
    seed: int = 42,
    scale_range: tuple[float, float] = (0.78, 1.25),
    bias_range: tuple[float, float] = (-0.05, 0.05),
) -> np.ndarray:
    """Deterministic, morphology-preserving stain augmentation in HED deconvolution space."""
    digest = hashlib.sha256(f"{seed}:{tile_key}:{aug_idx}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed_int)

    arr = np.clip(rgb[..., :3].astype(np.float64) / 255.0, 1e-6, 1.0)
    hed = rgb2hed(arr)
    scales = rng.uniform(scale_range[0], scale_range[1], size=(1, 1, 3))
    biases = rng.uniform(bias_range[0], bias_range[1], size=(1, 1, 3))
    hed_aug = hed * scales + biases
    rgb_aug = hed2rgb(hed_aug)
    # Subtle global illumination shift keeping edges/morphology fixed
    illum = float(rng.uniform(0.94, 1.06))
    return np.clip(np.round(rgb_aug * illum * 255.0), 0.0, 255.0).astype(np.uint8)
