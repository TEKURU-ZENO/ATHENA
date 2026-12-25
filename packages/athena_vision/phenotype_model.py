"""ATHENA WS1 Stage 3.1C (H1.2): multi-head U-Net for 5-class nuclear phenotyping.

Three decoder heads share one encoder:
  seg   2 logits   nucleus / background
  dist  1 scalar   per-instance normalized distance transform in [0, 1]
  cls   6 logits   background + 5 PanNuke classes

Instances are recovered by marker-controlled watershed: `dist` supplies interior markers so
touching nuclei split, and `seg` supplies the basin mask. The per-instance phenotype is the
argmax of the MEAN SOFTMAX over the instance's pixels (not a per-pixel majority vote): averaging
probabilities lets confident pixels outweigh a larger number of barely-confident ones, and it
yields the calibrated confidence reported for each nucleus. The confidence is renormalised to
p(class | nucleus) so it is a phenotype probability rather than p(class and foreground).

This replaces the Phase 2 heuristic shape classes (small_round / large / elongated / other),
which were morphological descriptors and never validated cell identities. Unlike HoVer-Net's
horizontal/vertical map regression, the single normalized-distance head keeps the model inside
an 8 GB laptop GPU budget while preserving marker-based instance separation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASS_LOGITS = 6  # background + 5 phenotypes


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class PhenotypeUNet(nn.Module):
    """Compact 4-level U-Net with three task heads."""

    def __init__(self, width: int = 32, in_ch: int = 3):
        super().__init__()
        w = width
        self.enc1 = _block(in_ch, w)
        self.enc2 = _block(w, w * 2)
        self.enc3 = _block(w * 2, w * 4)
        self.enc4 = _block(w * 4, w * 8)
        self.bottleneck = _block(w * 8, w * 16)
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(w * 16, w * 8, 2, stride=2)
        self.dec4 = _block(w * 16, w * 8)
        self.up3 = nn.ConvTranspose2d(w * 8, w * 4, 2, stride=2)
        self.dec3 = _block(w * 8, w * 4)
        self.up2 = nn.ConvTranspose2d(w * 4, w * 2, 2, stride=2)
        self.dec2 = _block(w * 4, w * 2)
        self.up1 = nn.ConvTranspose2d(w * 2, w, 2, stride=2)
        self.dec1 = _block(w * 2, w)

        self.head_seg = nn.Conv2d(w, 2, 1)
        self.head_dist = nn.Conv2d(w, 1, 1)
        self.head_cls = nn.Conv2d(w, N_CLASS_LOGITS, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return {
            "seg": self.head_seg(d1),
            "dist": torch.sigmoid(self.head_dist(d1)).squeeze(1),
            "cls": self.head_cls(d1),
        }


class ResNetPhenotypeUNet(nn.Module):
    """U-Net with an ImageNet-pretrained ResNet-34 encoder and the same three heads.

    The from-scratch `PhenotypeUNet` plateaued on PanNuke fold2 at bPQ ~0.53 / mPQ ~0.17 with
    the Dead class collapsing to exactly 0.0 (see
    artifacts/h1_2_arch_selection_scratch_unet_history.json). With only 2,656 training patches
    the classification head has too little signal to separate five phenotypes from random
    initialisation, so the encoder is initialised from ImageNet instead.

    The architecture choice was made on fold2, which the registered boundaries designate for
    tuning and model selection. fold3 was not read.
    """

    def __init__(self, pretrained: bool = True, decoder_width: int = 32):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet34(weights=weights)

        # ResNet-34 stage outputs at /2, /4, /8, /16, /32 with 64, 64, 128, 256, 512 channels.
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # -> /2, 64
        self.pool = net.maxpool                                   # -> /4
        self.layer1 = net.layer1                                  # /4,  64
        self.layer2 = net.layer2                                  # /8,  128
        self.layer3 = net.layer3                                   # /16, 256
        self.layer4 = net.layer4                                   # /32, 512

        w = decoder_width
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = _block(256 + 256, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = _block(128 + 128, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = _block(64 + 64, 64)
        self.up1 = nn.ConvTranspose2d(64, w * 2, 2, stride=2)
        self.dec1 = _block(w * 2 + 64, w * 2)
        # Final /2 -> /1 upsample; the stem halves resolution before any skip is taken.
        self.up0 = nn.ConvTranspose2d(w * 2, w, 2, stride=2)
        self.dec0 = _block(w, w)

        self.head_seg = nn.Conv2d(w, 2, 1)
        self.head_dist = nn.Conv2d(w, 1, 1)
        self.head_cls = nn.Conv2d(w, N_CLASS_LOGITS, 1)

        # ImageNet normalisation, applied inside forward so callers keep passing [0,1] RGB.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = (x - self.mean) / self.std
        s = self.stem(x)          # /2,  64
        e1 = self.layer1(self.pool(s))  # /4,  64
        e2 = self.layer2(e1)      # /8,  128
        e3 = self.layer3(e2)      # /16, 256
        e4 = self.layer4(e3)      # /32, 512

        d4 = self.dec4(torch.cat([self.up4(e4), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s], dim=1))
        d0 = self.dec0(self.up0(d1))

        return {
            "seg": self.head_seg(d0),
            "dist": torch.sigmoid(self.head_dist(d0)).squeeze(1),
            "cls": self.head_cls(d0),
        }


def build_model(arch: str = "resnet34_unet", width: int = 32, pretrained: bool = True) -> nn.Module:
    if arch == "resnet34_unet":
        return ResNetPhenotypeUNet(pretrained=pretrained, decoder_width=width)
    if arch == "scratch_unet":
        return PhenotypeUNet(width=width)
    raise ValueError(f"unknown arch {arch!r}")


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice over the foreground channel; stabilises training under class imbalance."""
    probs = torch.softmax(logits, dim=1)[:, 1]
    tgt = (target == 1).float()
    num = 2.0 * (probs * tgt).sum(dim=(1, 2)) + eps
    den = probs.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2)) + eps
    return (1.0 - num / den).mean()


def multiclass_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean soft Dice over the five phenotype channels (background excluded).

    Background dominates pixel count; excluding it stops the rare classes, above all Dead,
    from being optimised away.
    """
    probs = torch.softmax(logits, dim=1)
    losses = []
    for c in range(1, N_CLASS_LOGITS):
        p = probs[:, c]
        t = (target == c).float()
        num = 2.0 * (p * t).sum(dim=(1, 2)) + eps
        den = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2)) + eps
        losses.append(1.0 - num / den)
    return torch.stack(losses, dim=0).mean()


class PhenotypeLoss(nn.Module):
    """Composite objective: segmentation + distance regression + phenotype classification.

    `class_weights` counteracts the ~27:1 Neoplastic-to-Dead instance imbalance in PanNuke.
    MSE on the distance head is restricted to foreground pixels, since background distance is
    trivially zero and would otherwise dominate the term.
    """

    def __init__(self, class_weights: torch.Tensor | None = None,
                 w_seg: float = 1.0, w_dist: float = 2.0, w_cls: float = 1.0):
        super().__init__()
        self.w_seg, self.w_dist, self.w_cls = w_seg, w_dist, w_cls
        self.register_buffer(
            "class_weights",
            class_weights if class_weights is not None else torch.ones(N_CLASS_LOGITS),
        )

    def forward(self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seg_t = batch["seg"]
        dist_t = batch["dist"]
        cls_t = batch["cls"]

        l_seg = F.cross_entropy(out["seg"], seg_t) + dice_loss(out["seg"], seg_t)

        fg = (seg_t == 1)
        if fg.any():
            l_dist = F.mse_loss(out["dist"][fg], dist_t[fg])
        else:
            l_dist = out["dist"].sum() * 0.0

        l_cls = F.cross_entropy(out["cls"], cls_t, weight=self.class_weights.to(out["cls"].dtype))
        l_cls = l_cls + multiclass_dice_loss(out["cls"], cls_t)

        total = self.w_seg * l_seg + self.w_dist * l_dist + self.w_cls * l_cls
        return {"total": total, "seg": l_seg.detach(), "dist": l_dist.detach(), "cls": l_cls.detach()}


def _drop_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove connected components with area < min_area.

    Written out rather than calling skimage.remove_small_objects, whose min_size/max_size
    parameter changed meaning in 0.26 (strictly-less-than became less-than-or-equal). An
    off-by-one in the nucleus size floor would silently shift every count we report.
    """
    from scipy import ndimage as ndi

    lab, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lab.reshape(-1))
    keep = sizes >= min_area
    keep[0] = False
    return keep[lab]


def _drop_small_labels(labels: np.ndarray, min_area: int) -> np.ndarray:
    """Zero out labelled instances with area < min_area, preserving remaining ids."""
    out = labels.copy()
    if out.max() == 0:
        return out
    sizes = np.bincount(out.reshape(-1))
    small = np.flatnonzero(sizes < min_area)
    if small.size:
        out[np.isin(out, small)] = 0
    return out


@torch.no_grad()
def postprocess_instances(
    seg_prob: np.ndarray,
    dist: np.ndarray,
    cls_prob: np.ndarray,
    seg_thresh: float = 0.5,
    marker_thresh: float = 0.5,
    min_area: int = 15,
) -> tuple[np.ndarray, dict[int, dict[str, Any]]]:
    """Marker-controlled watershed from the three heads.

    Returns the instance label map and, per instance, its majority phenotype, the mean
    softmax confidence for that phenotype, and its pixel area.
    """
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    fg = _drop_small(seg_prob >= seg_thresh, min_area)
    if not fg.any():
        return np.zeros_like(seg_prob, dtype=np.int32), {}

    markers_bool = _drop_small((dist >= marker_thresh) & fg, 5)
    markers, n_markers = ndi.label(markers_bool)
    if n_markers == 0:
        markers, n_markers = ndi.label(fg)

    labels = watershed(-dist, markers=markers, mask=fg)
    labels = _drop_small_labels(labels, min_area)

    # Relabel contiguously so downstream metrics can index without gaps.
    uniq = [v for v in np.unique(labels) if v != 0]
    remap = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for new_id, old in enumerate(uniq, start=1):
        remap[old] = new_id
    labels = remap[labels]

    info: dict[int, dict[str, Any]] = {}
    if labels.max() > 0:
        objects = ndi.find_objects(labels)
        for i, sl in enumerate(objects, start=1):
            if sl is None:
                continue
            mask = labels[sl] == i
            # Mean softmax inside the instance, over the 5 phenotype channels.
            probs = cls_prob[1:, sl[0], sl[1]][:, mask].mean(axis=1)
            cls_id = int(np.argmax(probs)) + 1
            # Renormalise to p(class | nucleus) before reporting confidence. The raw value is
            # p(class AND foreground) from the 6-way softmax, so an instance the model is sure
            # is Connective-given-nucleus but only 20% sure is foreground would otherwise
            # report confidence 0.20 and make the ECE measure phantom under-confidence.
            total = float(probs.sum())
            norm = probs / total if total > 0 else probs
            info[i] = {
                "class_id": cls_id,
                "confidence": float(norm[cls_id - 1]),
                "area": int(mask.sum()),
                "probs": norm.astype(np.float32),
                "foreground_mass": total,
            }
    return labels, info
