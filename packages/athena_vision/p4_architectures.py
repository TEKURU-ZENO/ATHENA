"""ATHENA Phase 4.1 (WS-BIO / P4-103, P4-104): Multi-Task Pathology Architectures & Rare-Class Loss.

Implements:
- `HoVerPhenotypeNet`: ResNet34 shared visual encoder with specialized heads:
    * `seg`  (2 logits): binary nuclear foreground/background
    * `hv`   (2 scalars in [-1, 1]): horizontal & vertical center-of-mass distance gradients
    * `cls`  (6 logits): background + 5 canonical nuclear phenotypes
    * `comp` (5 logits): tissue compartment (Unassigned, Tumour, Stroma, Immune, Necrosis)
    * `bnd`  (3 logits): background / nuclear interior / nuclear boundary
- `StarDistPhenotypeNet`: star-convex radial distance (N=32 rays) + object probability + class head.
- `CellposeFlowNet`: 2D gradient flow field + probability + class head.
- `BoundaryCenterUNet`: lightweight boundary + centroid heatmap U-Net ablation.
- `compute_hv_and_boundary_targets`: exact per-instance horizontal/vertical maps & boundary targets.
- `decode_hover_instances`: Sobel gradient-energy marker watershed separating touching nuclei.
- `ClassBalancedFocalLoss`: effective-number class-balanced focal loss addressing rare Dead nuclei.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from .phenotype_model import N_CLASS_LOGITS, _block


def compute_hv_and_boundary_targets(
    inst_map: np.ndarray,
    type_map: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute HoVer-Net [-1, 1] H/V maps, 3-class boundary target, and optional compartment target."""
    h, w = inst_map.shape
    hv = np.zeros((2, h, w), dtype=np.float32)
    bnd = np.zeros((h, w), dtype=np.int64)  # 0=bg, 1=interior, 2=boundary

    slices = ndi.find_objects(inst_map)
    for iid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = inst_map[sl] == iid
        ys, xs = np.nonzero(sub)
        if len(ys) == 0:
            continue
        cy = float(ys.mean())
        cx = float(xs.mean())
        dy = ys.astype(np.float32) - cy
        dx = xs.astype(np.float32) - cx
        max_dy = max(float(np.max(np.abs(dy))), 1.0)
        max_dx = max(float(np.max(np.abs(dx))), 1.0)
        hv_sub0 = hv[0, sl[0], sl[1]]
        hv_sub1 = hv[1, sl[0], sl[1]]
        hv_sub0[ys, xs] = dx / max_dx
        hv_sub1[ys, xs] = dy / max_dy

        eroded = ndi.binary_erosion(sub, iterations=1)
        boundary = sub & (~eroded)
        bnd_sub = bnd[sl[0], sl[1]]
        bnd_sub[eroded] = 1
        bnd_sub[boundary] = 2

    out: dict[str, np.ndarray] = {"hv": hv, "boundary": bnd}
    if type_map is not None:
        comp = np.zeros((h, w), dtype=np.int64)
        comp[(type_map == 1) | (type_map == 5)] = 1  # Tumour
        comp[type_map == 3] = 2  # Stroma
        comp[type_map == 2] = 3  # Immune
        comp[type_map == 4] = 4  # Necrosis
        out["compartment"] = comp
    return out


class ClassBalancedFocalLoss(nn.Module):
    """Effective-number class-balanced focal loss targeting rare phenotypes (e.g. Dead nuclei)."""

    def __init__(self, class_weights: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


def _hover_gradient_loss(pred_hv: torch.Tensor, target_hv: torch.Tensor, fg_mask: torch.Tensor) -> torch.Tensor:
    """HoVer-Net MSE + spatial gradient MSE over nuclear foreground pixels."""
    mask = fg_mask.unsqueeze(1).float()
    denom = mask.sum().clamp_min(1.0) * 2.0
    mse = (((pred_hv - target_hv) ** 2) * mask).sum() / denom
    # Spatial finite differences emphasize sharp nuclear boundaries between touching cells
    dx_pred = pred_hv[:, :, :, 1:] - pred_hv[:, :, :, :-1]
    dx_true = target_hv[:, :, :, 1:] - target_hv[:, :, :, :-1]
    dy_pred = pred_hv[:, :, 1:, :] - pred_hv[:, :, :-1, :]
    dy_true = target_hv[:, :, 1:, :] - target_hv[:, :, :-1, :]
    m_x = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    m_y = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    grad_x = (((dx_pred - dx_true) ** 2) * m_x).sum() / (m_x.sum().clamp_min(1.0) * 2.0)
    grad_y = (((dy_pred - dy_true) ** 2) * m_y).sum() / (m_y.sum().clamp_min(1.0) * 2.0)
    return mse + grad_x + grad_y


class HoVerPhenotypeNet(nn.Module):
    """ResNet34 shared visual encoder with HoVer-Net H/V + multi-task phenotype/compartment/boundary heads."""

    def __init__(
        self,
        pretrained: bool = True,
        n_classes: int = N_CLASS_LOGITS,
        n_compartments: int = 5,
        enable_compartment_head: bool = True,
        enable_boundary_head: bool = True,
    ) -> None:
        super().__init__()
        import torchvision.models as tvm

        weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.resnet34(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64, H/2
        self.pool0 = backbone.maxpool
        self.layer1 = backbone.layer1  # 64, H/4
        self.layer2 = backbone.layer2  # 128, H/8
        self.layer3 = backbone.layer3  # 256, H/16
        self.layer4 = backbone.layer4  # 512, H/32

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = _block(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = _block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = _block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec1 = _block(128, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec0 = _block(32, 32)

        # Dedicated HoVer-Net H/V refinement branch so instance separation gradients don't fight class logits
        self.hv_branch = _block(32, 32)
        self.cls_branch = _block(32, 32)

        self.head_seg = nn.Conv2d(32, 2, 1)
        self.head_hv = nn.Conv2d(32, 2, 1)
        self.head_cls = nn.Conv2d(32, n_classes, 1)
        self.enable_compartment_head = enable_compartment_head
        self.enable_boundary_head = enable_boundary_head
        self.head_comp = nn.Conv2d(32, n_compartments, 1) if enable_compartment_head else None
        self.head_bnd = nn.Conv2d(32, 3, 1) if enable_boundary_head else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s0 = self.stem(x)
        e1 = self.layer1(self.pool0(s0))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        d4 = self.dec4(torch.cat([self.up4(e4), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s0], dim=1))
        d0 = self.dec0(self.up0(d1))

        f_hv = self.hv_branch(d0)
        f_cls = self.cls_branch(d0)
        out: dict[str, torch.Tensor] = {
            "seg": self.head_seg(f_hv),
            "hv": torch.tanh(self.head_hv(f_hv)),
            "cls": self.head_cls(f_cls),
        }
        if self.head_comp is not None:
            out["comp"] = self.head_comp(f_cls)
        if self.head_bnd is not None:
            out["bnd"] = self.head_bnd(f_hv)
        return out


class StarDistPhenotypeNet(nn.Module):
    """StarDist-style radial distance (n_rays=32) + object probability + phenotype classification U-Net."""

    def __init__(self, width: int = 32, n_rays: int = 32, n_classes: int = N_CLASS_LOGITS) -> None:
        super().__init__()
        self.n_rays = n_rays
        self.enc1 = _block(3, width)
        self.enc2 = _block(width, width * 2)
        self.enc3 = _block(width * 2, width * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = _block(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = _block(width * 2, width)
        self.head_prob = nn.Conv2d(width, 1, 1)
        self.head_rays = nn.Conv2d(width, n_rays, 1)
        self.head_cls = nn.Conv2d(width, n_classes, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return {
            "obj_prob": torch.sigmoid(self.head_prob(d1)),
            "radial_dists": F.softplus(self.head_rays(d1)),
            "cls": self.head_cls(d1),
        }


class CellposeFlowNet(nn.Module):
    """Cellpose-style 2D gradient flow field + nuclear mask probability + phenotype head."""

    def __init__(self, width: int = 32, n_classes: int = N_CLASS_LOGITS) -> None:
        super().__init__()
        self.enc1 = _block(3, width)
        self.enc2 = _block(width, width * 2)
        self.enc3 = _block(width * 2, width * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = _block(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = _block(width * 2, width)
        self.head_flow = nn.Conv2d(width, 2, 1)
        self.head_prob = nn.Conv2d(width, 1, 1)
        self.head_cls = nn.Conv2d(width, n_classes, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return {
            "flows": torch.tanh(self.head_flow(d1)),
            "cell_prob": torch.sigmoid(self.head_prob(d1)),
            "cls": self.head_cls(d1),
        }


class BoundaryCenterUNet(nn.Module):
    """Boundary + center-heatmap U-Net ablation isolating explicit nuclear boundary supervision."""

    def __init__(self, width: int = 32, n_classes: int = N_CLASS_LOGITS) -> None:
        super().__init__()
        self.enc1 = _block(3, width)
        self.enc2 = _block(width, width * 2)
        self.enc3 = _block(width * 2, width * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = _block(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = _block(width * 2, width)
        self.head_bnd = nn.Conv2d(width, 3, 1)
        self.head_center = nn.Conv2d(width, 1, 1)
        self.head_cls = nn.Conv2d(width, n_classes, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return {
            "bnd": self.head_bnd(d1),
            "center": torch.sigmoid(self.head_center(d1)),
            "cls": self.head_cls(d1),
        }


def decode_hover_instances(
    seg_probs: np.ndarray,
    hv_map: np.ndarray,
    cls_probs: np.ndarray,
    *,
    seg_thresh: float = 0.5,
    energy_thresh: float = 0.40,
    min_area: int = 12,
    temperature: float = 1.0,
) -> tuple[np.ndarray, dict[int, int], dict[int, float], dict[int, np.ndarray]]:
    """HoVer-Net Sobel gradient-energy marker watershed + calibrated per-instance phenotype decoding.

    Returns (inst_map, {inst_id: class_1..5}, {inst_id: confidence}, {inst_id: probs_5}).
    """
    fg = seg_probs >= seg_thresh
    fg = ndi.binary_fill_holes(fg)
    if not fg.any():
        h, w = seg_probs.shape
        return np.zeros((h, w), dtype=np.int32), {}, {}, {}

    # Horizontal derivative of H-map and vertical derivative of V-map peak at touching boundaries
    sobel_h = ndi.sobel(hv_map[0], axis=1)
    sobel_v = ndi.sobel(hv_map[1], axis=0)
    overall = np.maximum(np.abs(sobel_h), np.abs(sobel_v))
    # Normalize boundary energy to [0, 1] inside foreground
    p99 = float(np.percentile(overall[fg], 99)) if fg.any() else 1.0
    overall = np.clip(overall / max(p99, 1e-4), 0.0, 1.0)
    overall = ndi.gaussian_filter(overall, sigma=0.8)

    # Interior markers where foreground is present and boundary energy is low
    markers_mask = fg & (overall < energy_thresh)
    markers_mask = ndi.binary_opening(markers_mask, iterations=1)
    markers, n_mark = ndi.label(markers_mask)
    if n_mark == 0:
        markers, _ = ndi.label(fg)

    # Distance-modulated energy landscape ensures watershed splits cleanly along HV discontinuities
    dist_fg = ndi.distance_transform_edt(fg)
    dist_norm = dist_fg / max(float(dist_fg.max()), 1.0)
    landscape = overall - 0.5 * dist_norm
    raw_inst = watershed(landscape, markers, mask=fg)

    # Temperature-scaled class probabilities over 5 foreground classes
    if temperature != 1.0 and temperature > 0:
        log_p = np.log(np.clip(cls_probs[1:], 1e-7, 1.0)) / float(temperature)
        log_p -= np.max(log_p, axis=0, keepdims=True)
        fg_probs = np.exp(log_p)
        fg_probs /= np.sum(fg_probs, axis=0, keepdims=True)
    else:
        fg_probs = cls_probs[1:]
        s = np.sum(fg_probs, axis=0, keepdims=True)
        fg_probs = fg_probs / np.maximum(s, 1e-7)

    inst_map = np.zeros_like(raw_inst, dtype=np.int32)
    cls_map: dict[int, int] = {}
    conf_map: dict[int, float] = {}
    prob_map: dict[int, np.ndarray] = {}
    next_id = 1
    for rid in np.unique(raw_inst):
        if rid <= 0:
            continue
        m = raw_inst == rid
        if int(m.sum()) < min_area:
            continue
        mean_p = fg_probs[:, m].mean(axis=1)
        mean_p = mean_p / max(float(mean_p.sum()), 1e-7)
        c_idx = int(np.argmax(mean_p)) + 1
        inst_map[m] = next_id
        cls_map[next_id] = c_idx
        conf_map[next_id] = float(mean_p[c_idx - 1])
        prob_map[next_id] = mean_p.astype(np.float32)
        next_id += 1

    return inst_map, cls_map, conf_map, prob_map


def hover_multitask_loss(
    out: dict[str, torch.Tensor],
    seg_t: torch.Tensor,
    hv_t: torch.Tensor,
    cls_t: torch.Tensor,
    *,
    focal_cls_loss: ClassBalancedFocalLoss,
    bnd_t: torch.Tensor | None = None,
    comp_t: torch.Tensor | None = None,
    w_hv: float = 2.0,
    w_cls: float = 1.5,
    w_bnd: float = 0.5,
    w_comp: float = 0.3,
) -> torch.Tensor:
    """Composite multi-task loss with ablatable compartment and boundary terms."""
    seg_ce = F.cross_entropy(out["seg"], seg_t)
    seg_p = torch.softmax(out["seg"], dim=1)[:, 1]
    fg_f = seg_t.float()
    dice = 1.0 - (2.0 * (seg_p * fg_f).sum() + 1.0) / (seg_p.sum() + fg_f.sum() + 1.0)
    loss_seg = seg_ce + dice

    loss_hv = _hover_gradient_loss(out["hv"], hv_t, seg_t > 0)
    loss_cls = focal_cls_loss(out["cls"], cls_t)
    total = loss_seg + w_hv * loss_hv + w_cls * loss_cls

    if "bnd" in out and bnd_t is not None and w_bnd > 0:
        total = total + w_bnd * F.cross_entropy(out["bnd"], bnd_t)
    if "comp" in out and comp_t is not None and w_comp > 0:
        total = total + w_comp * F.cross_entropy(out["comp"], comp_t)
    return total
