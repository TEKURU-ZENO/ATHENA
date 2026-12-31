"""ATHENA WS1 Stage 3.1C (P3-103): H1.2 multi-class nuclear phenotyping experiment.

Protocol, fixed before any fold3 pixel is read:

  fold1  BENCHMARK_TRAIN  gradient updates only; never evaluated or reported
  fold2  BENCHMARK_TRAIN  architecture choice and epoch selection
  fold3  BENCHMARK_TEST   ONE locked evaluation; no tuning, no model selection, no re-runs

Post-processing thresholds (seg_thresh, marker_thresh, min_area) are NOT tuned. They stay at
their declared defaults, are frozen before fold3 is read, and are recorded in the frozen config.
No sweep over them was run on any split. This is stated explicitly because a pre-registration
claiming a tuning step that never happened is itself a provenance defect.

Architecture was selected on fold2: a from-scratch U-Net plateaued at bPQ ~0.53 / mPQ ~0.17 with
the Dead class collapsing to exactly 0.0 (recorded in
artifacts/h1_2_arch_selection_scratch_unet_history.json), so an ImageNet-pretrained ResNet-34
encoder was adopted. fold3 was not read at any point in that decision.

Pre-registered metric mapping for the H1.2 acceptance criterion
`multiclass_phenotype_pq >= 0.55`:

  PRIMARY   mPQ (patch-first) - per patch, mean PQ over the phenotypes defined in that patch,
            then mean over patches. This is the published PanNuke ordering, so it is the one
            comparable to the HoVer-Net reference values quoted below.
  SECONDARY mPQ (class-first) - per class, mean over the patches where it is defined, then mean
            over classes. Weights rare classes far more heavily (Dead is GT-present in only
            ~3.6% of fold3 patches yet would carry a flat 1/5), so it runs systematically lower.
  SECONDARY bPQ  - binary PQ, nuclei pooled, comparable to the v2.4 MoNuSeg baseline 0.4956
  SECONDARY multi-class detection F1 - detected at IoU > 0.5 AND typed correctly

Both mPQ orderings are always reported. The gate is read against the patch-first value.

The registered 0.55 threshold is recorded here as being ABOVE published state of the art for
mPQ on PanNuke (HoVer-Net reports mPQ ~0.46, bPQ ~0.66). That is a governance observation about
the threshold, not a licence to swap in whichever metric clears the bar: the primary metric is
fixed in this module before the locked run and is reported whatever it shows.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .pannuke_data import (
    CACHE_DIR,
    LUNG_TISSUE_INDEX,
    PANNUKE_CLASSES,
    PanNukeFold,
    build_fold_cache,
    normalized_distance_map,
    sha256_file,
)
from .phenotype_metrics import PhenotypeEvaluator
from .phenotype_model import PhenotypeLoss, build_model, postprocess_instances
from .stain_invariance import augment_stain_hed

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
PROCESSED = ROOT / "data" / "processed"

HYPOTHESIS_ID = "H1.2"
STAGE = "3.1C-P3-103"

PRIMARY_METRIC = "mpq"
REGISTERED_THRESHOLD = 0.55
LITERATURE_REFERENCE = {
    "hovernet_pannuke_mpq": 0.4629,
    "hovernet_pannuke_bpq": 0.6596,
    "source": "Gamper et al. PanNuke / Graham et al. HoVer-Net published benchmark values",
    "note": "Registered mPQ threshold 0.55 exceeds published SOTA mPQ; a FAIL is the expected honest outcome.",
}


@dataclass
class TrainConfig:
    seed: int = 42
    arch: str = "resnet34_unet"
    pretrained: bool = True
    width: int = 32
    epochs: int = 40
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    stain_aug_prob: float = 0.5
    amp: bool = True
    num_workers: int = 0
    val_every: int = 4
    val_subset: int = 400
    seg_thresh: float = 0.5
    marker_thresh: float = 0.5
    min_area: int = 15


class PanNukePatches(Dataset):
    """Patch dataset with deterministic, morphology-preserving augmentation.

    Geometric augmentation is restricted to flips and 90-degree rotations, which map label maps
    exactly and introduce no interpolation artefacts into instance boundaries. Colour variation
    uses the HED stain augmentation written for H1.1, so the phenotype model is exposed to the
    same stain variability that H1.1 found the survival pipeline could not absorb.
    """

    def __init__(self, fold: int, train: bool, cfg: TrainConfig, indices: np.ndarray | None = None):
        self.data = PanNukeFold(fold)
        self.train = train
        self.cfg = cfg
        self.indices = np.arange(len(self.data)) if indices is None else np.asarray(indices)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        idx = int(self.indices[i])
        image = np.array(self.data.images[idx])
        inst = np.array(self.data.inst[idx]).astype(np.int32)
        typ = np.array(self.data.type[idx]).astype(np.int64)

        if self.train:
            rng = np.random.default_rng(self.cfg.seed * 1_000_003 + self.epoch * 100_003 + idx)
            k = int(rng.integers(0, 4))
            if k:
                image, inst, typ = np.rot90(image, k, (0, 1)), np.rot90(inst, k), np.rot90(typ, k)
            if rng.random() < 0.5:
                image, inst, typ = image[:, ::-1], inst[:, ::-1], typ[:, ::-1]
            if rng.random() < 0.5:
                image, inst, typ = image[::-1], inst[::-1], typ[::-1]
            image, inst, typ = np.ascontiguousarray(image), np.ascontiguousarray(inst), np.ascontiguousarray(typ)
            if rng.random() < self.cfg.stain_aug_prob:
                image = augment_stain_hed(
                    image, tile_key=f"f{self.data.fold}:{idx}",
                    aug_idx=self.epoch, seed=self.cfg.seed,
                )

        dist = normalized_distance_map(inst)
        x = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
        return {
            "image": x,
            "seg": torch.from_numpy((inst > 0).astype(np.int64)),
            "dist": torch.from_numpy(dist),
            "cls": torch.from_numpy(typ),
            "index": torch.tensor(idx, dtype=torch.long),
        }


def compute_class_weights(fold: int, sample: int | None = None, seed: int = 42,
                          max_weight: float = 8.0) -> torch.Tensor:
    """Inverse-sqrt pixel-frequency weights over the six class-map channels.

    Computed over the WHOLE fold by default. Sampling a subset is unsafe here: Dead is ~1.5%
    of instances and is absent from most patches, so a few-hundred-patch sample can report
    zero Dead pixels and silently assign it zero weight, which removes the rarest and
    clinically most interesting phenotype from the objective entirely.

    Inverse-sqrt rather than inverse-frequency, capped at `max_weight`: full inverse weighting
    on a class this rare makes the classification head oscillate.
    """
    data = PanNukeFold(fold)
    if sample is None:
        idx = np.arange(len(data))
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(data), size=min(sample, len(data)), replace=False)

    counts = np.zeros(6, dtype=np.int64)
    for i in idx:
        t = np.array(data.type[int(i)])
        counts += np.bincount(t.reshape(-1), minlength=6)

    if (counts[1:] == 0).any():
        missing = [PANNUKE_CLASSES[c - 1] for c in range(1, 6) if counts[c] == 0]
        raise ValueError(
            f"No pixels found for phenotype(s) {missing} when computing class weights. "
            "Refusing to train with a zero-weighted phenotype."
        )

    freq = counts / counts.sum()
    w = 1.0 / np.sqrt(freq)
    w = w / w.mean()
    w = np.clip(w, 0.0, max_weight)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_patch(model: Any, image: np.ndarray, device: torch.device, cfg: TrainConfig):
    """Run the model on one uint8 HWC patch and return (inst_map, type_map, info)."""
    x = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    out = model(x)
    seg_prob = torch.softmax(out["seg"], dim=1)[0, 1].float().cpu().numpy()
    dist = out["dist"][0].float().cpu().numpy()
    cls_prob = torch.softmax(out["cls"], dim=1)[0].float().cpu().numpy()

    labels, info = postprocess_instances(
        seg_prob, dist, cls_prob,
        seg_thresh=cfg.seg_thresh, marker_thresh=cfg.marker_thresh, min_area=cfg.min_area,
    )
    type_map = np.zeros_like(labels, dtype=np.uint8)
    for inst_id, meta in info.items():
        type_map[labels == inst_id] = meta["class_id"]
    return labels, type_map, info


def evaluate_fold(
    model: Any, fold: int, device: torch.device, cfg: TrainConfig,
    indices: np.ndarray | None = None, tag: str = "",
) -> dict[str, Any]:
    """Full instance+phenotype evaluation over a fold (or a subset of it)."""
    data = PanNukeFold(fold)
    idx = np.arange(len(data)) if indices is None else np.asarray(indices)
    model.eval()

    overall = PhenotypeEvaluator()
    lung = PhenotypeEvaluator()
    t0 = time.time()
    for n, i in enumerate(idx):
        i = int(i)
        image = np.array(data.images[i])
        gt_inst = np.array(data.inst[i]).astype(np.int32)
        gt_type = np.array(data.type[i])
        pred_inst, pred_type, info = predict_patch(model, image, device, cfg)
        overall.add(gt_inst, gt_type, pred_inst, pred_type, info)
        if int(data.tissue[i]) == LUNG_TISSUE_INDEX:
            lung.add(gt_inst, gt_type, pred_inst, pred_type, info)
        if tag and (n + 1) % 250 == 0:
            print(f"  [{tag}] {n + 1}/{len(idx)}  ({time.time() - t0:.0f}s)", flush=True)

    res = {"overall": overall.summary()}
    res["lung_subset"] = lung.summary() if lung.n_patches else {"n_patches": 0}
    res["lung_subset_caveat"] = (
        f"Lung is {lung.n_patches} of {len(idx)} evaluated patches. Reported as a DIAGNOSTIC; "
        "it is not a registered acceptance criterion and the sample is too small for a "
        "confident LUAD-specific claim."
    )
    return res


def train_h1_2(cfg: TrainConfig | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    """Train on fold1, select the epoch on fold2. Never touches fold3."""
    cfg = cfg or TrainConfig()
    out_dir = out_dir or ARTIFACTS
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for f in (1, 2):
        build_fold_cache(f, verbose=False)

    train_ds = PanNukePatches(1, train=True, cfg=cfg)
    loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), drop_last=True,
    )

    val_data = PanNukeFold(2)
    rng = np.random.default_rng(cfg.seed)
    val_idx = rng.choice(len(val_data), size=min(cfg.val_subset, len(val_data)), replace=False)
    # Always keep the lung patches in the monitoring subset so the diagnostic is trackable.
    val_idx = np.unique(np.concatenate([val_idx, val_data.lung_indices()]))

    model = build_model(cfg.arch, width=cfg.width, pretrained=cfg.pretrained).to(device)
    weights = compute_class_weights(1, seed=cfg.seed)
    criterion = PhenotypeLoss(class_weights=weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and device.type == "cuda"))

    print(f"[H1.2] device={device} train={len(train_ds)} val_monitor={len(val_idx)} "
          f"class_weights={[round(float(w), 3) for w in weights]}", flush=True)

    history: list[dict[str, Any]] = []
    best = {"mpq": -1.0, "epoch": -1}
    ckpt_path = out_dir / "h1_2_phenotype_unet.pt"

    for epoch in range(1, cfg.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        agg = {"total": 0.0, "seg": 0.0, "dist": 0.0, "cls": 0.0}
        nb = 0
        t0 = time.time()
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cfg.amp and device.type == "cuda")):
                out = model(batch["image"])
                losses = criterion(out, batch)
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            for k in agg:
                agg[k] += float(losses[k].detach())
            nb += 1
        sched.step()
        for k in agg:
            agg[k] /= max(nb, 1)

        rec: dict[str, Any] = {"epoch": epoch, "train_loss": agg, "secs": round(time.time() - t0, 1)}

        if epoch % cfg.val_every == 0 or epoch == cfg.epochs:
            val = evaluate_fold(model, 2, device, cfg, indices=val_idx)
            rec["val"] = {
                "mpq": val["overall"]["mpq"],
                "bpq": val["overall"]["binary_pq"],
                "mc_f1": val["overall"]["multiclass_detection"]["f1"],
                "det_f1": val["overall"]["detection"]["f1"],
                "per_class_pq": val["overall"]["per_class_pq"],
            }
            if val["overall"]["mpq"] > best["mpq"]:
                best = {"mpq": val["overall"]["mpq"], "epoch": epoch}
                torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": epoch}, ckpt_path)
                rec["checkpoint_saved"] = True
            print(f"[H1.2] ep{epoch:02d} loss={agg['total']:.4f} "
                  f"val_mPQ={val['overall']['mpq']:.4f} val_bPQ={val['overall']['binary_pq']:.4f} "
                  f"val_mcF1={val['overall']['multiclass_detection']['f1']:.4f} "
                  f"({rec['secs']}s)", flush=True)
        else:
            print(f"[H1.2] ep{epoch:02d} loss={agg['total']:.4f} ({rec['secs']}s)", flush=True)

        history.append(rec)
        (out_dir / "h1_2_training_history.json").write_text(json.dumps(history, indent=2))

    # Final full-fold2 selection run on the chosen checkpoint.
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    full_val = evaluate_fold(model, 2, device, cfg, tag="fold2-full")

    report = {
        "stage": STAGE,
        "hypothesis_id": HYPOTHESIS_ID,
        "phase": "VALIDATION_fold1_train_fold2_select",
        "test_fold3_opened": False,
        "config": asdict(cfg),
        "class_weights": [float(w) for w in weights],
        "selected_epoch": int(state["epoch"]),
        "selection_metric": PRIMARY_METRIC,
        "monitor_history": history,
        "fold2_full_validation": full_val,
        "primary_metric_definition": {
            "name": PRIMARY_METRIC,
            "description": "Mean panoptic quality across the five PanNuke phenotypes",
            "registered_threshold": REGISTERED_THRESHOLD,
            "literature_reference": LITERATURE_REFERENCE,
        },
    }
    (out_dir / "h1_2_validation_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"[H1.2] validation complete; selected epoch {state['epoch']} "
          f"fold2 mPQ={full_val['overall']['mpq']:.4f}", flush=True)
    return report


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _pretraining_provenance(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Record exactly which pretrained weights initialised the encoder."""
    if not cfg_dict.get("pretrained", False):
        return {"dataset_id": None, "used": False,
                "note": "encoder trained from random initialisation"}
    import torchvision
    from torchvision.models import ResNet34_Weights

    w = ResNet34_Weights.IMAGENET1K_V1
    return {
        "dataset_id": "IMAGENET-1K-PRETRAIN",
        "used": True,
        "weights_enum": "torchvision.models.ResNet34_Weights.IMAGENET1K_V1",
        "weights_url": str(w.url),
        "torchvision_version": torchvision.__version__,
        "role": "PRETRAINING_EXTERNAL",
        "note": (
            "Encoder initialisation only; ATHENA performs no tuning or evaluation on ImageNet. "
            "The HoVer-Net reference values compared against are also ImageNet-pretrained."
        ),
    }


def freeze_h1_2_config(out_dir: Path | None = None) -> dict[str, Any]:
    """Freeze the exact evaluation configuration BEFORE fold3 is read."""
    out_dir = out_dir or ARTIFACTS
    val_path = out_dir / "h1_2_validation_report.json"
    if not val_path.exists():
        raise FileNotFoundError("run train_h1_2 before freezing the locked-test configuration")
    val = json.loads(val_path.read_text())
    ckpt = out_dir / "h1_2_phenotype_unet.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint missing: {ckpt}")

    frozen = {
        "contract_id": "H1.2-FROZEN-LOCKED-TEST-CONFIG",
        "hypothesis_id": HYPOTHESIS_ID,
        "stage": STAGE,
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": "artifacts/h1_2_phenotype_unet.pt",
        # Pin the exact weights. Training rewrites this path on every fold2 improvement, so
        # without a digest a later or resumed run could be scored as the "locked" model.
        "checkpoint_sha256": _sha256_file(ckpt),
        # The encoder initialisation is an external data origin (registered in H1.2.yaml as
        # IMAGENET-1K-PRETRAIN). The weights are resolved from torchvision's download cache,
        # which nothing in this repo hashes, so pin the enum and library version: a torchvision
        # bump would otherwise silently change the initialisation behind a reproduced run.
        "pretraining": _pretraining_provenance(val["config"]),
        "selected_epoch": val["selected_epoch"],
        "config": val["config"],
        "primary_metric": PRIMARY_METRIC,
        "registered_threshold": REGISTERED_THRESHOLD,
        "secondary_metrics": ["binary_pq", "multiclass_detection_f1", "mean_aji"],
        "fold2_selection_mpq": val["fold2_full_validation"]["overall"]["mpq"],
        "locked_test_policy": "ONE evaluation on PanNuke fold3; no tuning, no reselection, no re-runs.",
        "literature_reference": LITERATURE_REFERENCE,
    }
    (out_dir / "h1_2_frozen_config.json").write_text(json.dumps(frozen, indent=2, default=float))
    return frozen


def run_h1_2_locked_test(out_dir: Path | None = None, allow_retest: bool = False) -> dict[str, Any]:
    """Single locked evaluation on PanNuke fold3."""
    out_dir = out_dir or ARTIFACTS
    report_path = out_dir / "h1_2_report.json"
    if report_path.exists() and not allow_retest:
        raise RuntimeError(
            "H1.2 locked test already executed (artifacts/h1_2_report.json exists). "
            "Re-running the locked benchmark test would invalidate it."
        )

    frozen_path = out_dir / "h1_2_frozen_config.json"
    if not frozen_path.exists():
        raise FileNotFoundError("freeze_h1_2_config() must run before the locked test")
    frozen = json.loads(frozen_path.read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = TrainConfig(**frozen["config"])
    ckpt = out_dir / "h1_2_phenotype_unet.pt"

    # Verify the weights ARE the frozen weights before a single fold3 pixel is read.
    expected_digest = frozen.get("checkpoint_sha256")
    if not expected_digest:
        raise RuntimeError(
            "frozen config carries no checkpoint_sha256; re-run freeze_h1_2_config() so the "
            "locked evaluation is pinned to specific weights"
        )
    actual_digest = _sha256_file(ckpt)
    if actual_digest != expected_digest:
        raise RuntimeError(
            f"checkpoint changed since freeze: expected {expected_digest}, got {actual_digest}. "
            "The locked test must score the frozen model; re-freeze or restore the checkpoint."
        )

    build_fold_cache(3, verbose=False)

    model = build_model(cfg.arch, width=cfg.width, pretrained=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if int(state.get("epoch", -1)) != int(frozen["selected_epoch"]):
        raise RuntimeError(
            f"checkpoint epoch {state.get('epoch')} != frozen selected_epoch "
            f"{frozen['selected_epoch']}"
        )
    model.load_state_dict(state["model"])

    # Verify the fold3 arrays themselves, not just the parquet they came from.
    fold3_digests = PanNukeFold(3, verify=True).verify_cache()

    print("[H1.2] LOCKED TEST on PanNuke fold3 (single evaluation)", flush=True)
    test = evaluate_fold(model, 3, device, cfg, tag="fold3-locked")

    primary = test["overall"][PRIMARY_METRIC]
    gate = {
        "primary_metric": PRIMARY_METRIC,
        "primary_value": primary,
        "registered_threshold": REGISTERED_THRESHOLD,
        "multiclass_phenotype_pq_ge_055": bool(primary >= REGISTERED_THRESHOLD),
        "secondary_binary_pq": test["overall"]["binary_pq"],
        "secondary_multiclass_detection_f1": test["overall"]["multiclass_detection"]["f1"],
        "secondary_mean_aji": test["overall"]["mean_aji"],
        "v2_4_monuseg_unet_pq_baseline": 0.4956,
        "literature_reference": LITERATURE_REFERENCE,
    }
    gate["verdict"] = "PASSED" if gate["multiclass_phenotype_pq_ge_055"] else "FAILED"

    report = {
        "stage": f"{STAGE}-LOCKED-TEST",
        "hypothesis_id": HYPOTHESIS_ID,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_config": frozen,
        "locked_test_fold3": test,
        "h1_2_acceptance_gate_evaluation": gate,
        "interpretation_caveat": (
            "PanNuke is pan-cancer across 19 tissues; lung is 51 of 2,722 fold3 patches (1.9%). "
            "A global PQ does not establish LUAD-specific phenotype validity. The lung subset is "
            "reported as a diagnostic only and is not a registered criterion."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"[H1.2] locked test complete: {PRIMARY_METRIC}={primary:.4f} verdict={gate['verdict']}", flush=True)
    return report
