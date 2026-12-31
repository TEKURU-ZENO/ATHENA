"""Execute Phase 4.1 (WS-BIO): Train HoVerPhenotypeNet (P4-H1.1), evaluate untouched MoNuSAC & SlideGraph (P4-H1.2)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_biology import (
    CANONICAL_NUCLEAR_CLASSES,
    MONUSAC_TO_COARSE_BIOLOGY,
    PANNUKE_TO_COARSE_BIOLOGY,
    MeasurementUnitSpace,
)
from athena_registry import prepare_registered_run, save_run_manifest
from athena_vision.h1_2_experiment import TrainConfig, compute_class_weights
from athena_vision.h1_3_experiment import _selection_split
from athena_vision.mpp_calibration import audit_tcga_luad_mpp_status
from athena_vision.p4_architectures import (
    ClassBalancedFocalLoss,
    HoVerPhenotypeNet,
    compute_hv_and_boundary_targets,
    decode_hover_instances,
    hover_multitask_loss,
)
from athena_vision.pannuke_data import PanNukeFold, build_fold_cache
from athena_vision.phenotype_metrics import PhenotypeEvaluator, panoptic_quality
from athena_vision.phenotype_model import build_model, postprocess_instances
from athena_vision.slide_graph import build_slide_graph_from_instances, estimate_required_tiles_for_icc

RAW = ROOT / "data" / "raw"
ARTIFACTS = ROOT / "artifacts"

COARSE_NAMES = ("Epithelial_Tumour", "Immune_Leukocyte")
COARSE_TO_IDX = {name: idx + 1 for idx, name in enumerate(COARSE_NAMES)}
MONUSAC_CAT_ID_TO_NAME = {0: "Ambiguous", 1: "Epithelial", 2: "Lymphocyte", 3: "Macrophage", 4: "Neutrophil"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HoVerPanNukeDataset(Dataset):
    """PanNuke dataset emitting RGB image + seg + HoVer H/V maps + cls + boundary + compartment targets."""

    def __init__(self, items: list[tuple[PanNukeFold, int]], train: bool = True, seed: int = 4101) -> None:
        self.items = items
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        fold, i = self.items[idx]
        img = np.array(fold.images[i], dtype=np.float32) / 255.0
        inst = np.array(fold.inst[i], dtype=np.int32)
        tmap = np.array(fold.type[i], dtype=np.int64)

        if self.train:
            if self.rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                inst = np.ascontiguousarray(inst[:, ::-1])
                tmap = np.ascontiguousarray(tmap[:, ::-1])
            if self.rng.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                inst = np.ascontiguousarray(inst[::-1, :])
                tmap = np.ascontiguousarray(tmap[::-1, :])
            k_rot = int(self.rng.integers(0, 4))
            if k_rot > 0:
                img = np.ascontiguousarray(np.rot90(img, k_rot))
                inst = np.ascontiguousarray(np.rot90(inst, k_rot))
                tmap = np.ascontiguousarray(np.rot90(tmap, k_rot))
            # Mild H&E stain / brightness-contrast jitter for acquisition robustness
            gain = self.rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
            bias = self.rng.uniform(-0.04, 0.04, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img * gain + bias, 0.0, 1.0)

        targets = compute_hv_and_boundary_targets(inst, tmap)
        seg = (inst > 0).astype(np.int64)
        return {
            "image": torch.from_numpy(img.transpose(2, 0, 1).copy()),
            "seg": torch.from_numpy(seg),
            "hv": torch.from_numpy(targets["hv"]),
            "cls": torch.from_numpy(tmap),
            "bnd": torch.from_numpy(targets["boundary"]),
            "comp": torch.from_numpy(targets["compartment"]),
        }


def _evaluate_hover_on_pannuke_items(
    model: HoVerPhenotypeNet,
    items: list[tuple[PanNukeFold, int]],
    device: torch.device,
    temperature: float = 1.0,
    max_items: int | None = None,
) -> dict[str, Any]:
    model.eval()
    ev = PhenotypeEvaluator()
    subset = items[:max_items] if max_items is not None else items
    with torch.no_grad():
        for fold, i in subset:
            img = np.array(fold.images[i], dtype=np.float32) / 255.0
            x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            out = model(x)
            seg_p = torch.softmax(out["seg"], dim=1)[0, 1].cpu().numpy()
            hv = out["hv"][0].cpu().numpy()
            cls_p = torch.softmax(out["cls"], dim=1)[0].cpu().numpy()
            p_inst, p_cls, p_conf, _ = decode_hover_instances(seg_p, hv, cls_p, temperature=temperature)
            p_tmap = np.zeros_like(p_inst, dtype=np.int32)
            for iid, cid in p_cls.items():
                p_tmap[p_inst == iid] = cid
            pred_info = {iid: {"confidence": float(c)} for iid, c in p_conf.items()}
            gt_inst = np.array(fold.inst[i], dtype=np.int32)
            gt_tmap = np.array(fold.type[i], dtype=np.int32)
            ev.add(gt_inst, gt_tmap, p_inst, p_tmap, pred_info=pred_info)
    return ev.summary()


def _predict_tiled_image(
    rgb_uint8: np.ndarray,
    model: torch.nn.Module,
    model_kind: str,
    device: torch.device,
    temperature: float = 1.0,
) -> tuple[np.ndarray, dict[int, int], dict[int, float], dict[int, np.ndarray]]:
    """Run overlapping 256x256 tiled inference over arbitrary-sized MoNuSAC images."""
    h, w, _ = rgb_uint8.shape
    tile = 256
    stride = 192
    pad_h = max(tile, ((h - 1) // stride + 1) * stride + (tile - stride)) if h > tile else tile
    pad_w = max(tile, ((w - 1) // stride + 1) * stride + (tile - stride)) if w > tile else tile
    padded = np.pad(rgb_uint8, ((0, pad_h - h), (0, pad_w - w), (0, 0)), mode="reflect")
    img_f = padded.astype(np.float32) / 255.0

    seg_acc = np.zeros((pad_h, pad_w), dtype=np.float32)
    cls_acc = np.zeros((6, pad_h, pad_w), dtype=np.float32)
    aux_acc = np.zeros((2 if model_kind == "hover" else 1, pad_h, pad_w), dtype=np.float32)
    w_acc = np.zeros((pad_h, pad_w), dtype=np.float32)

    ys = list(range(0, max(1, pad_h - tile + 1), stride))
    if ys[-1] + tile < pad_h:
        ys.append(pad_h - tile)
    xs = list(range(0, max(1, pad_w - tile + 1), stride))
    if xs[-1] + tile < pad_w:
        xs.append(pad_w - tile)

    model.eval()
    with torch.no_grad():
        for y0 in ys:
            for x0 in xs:
                patch = img_f[y0 : y0 + tile, x0 : x0 + tile]
                inp = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).to(device)
                out = model(inp)
                seg_p = torch.softmax(out["seg"], dim=1)[0, 1].cpu().numpy()
                cls_p = torch.softmax(out["cls"], dim=1)[0].cpu().numpy()
                seg_acc[y0 : y0 + tile, x0 : x0 + tile] += seg_p
                cls_acc[:, y0 : y0 + tile, x0 : x0 + tile] += cls_p
                if model_kind == "hover":
                    aux_acc[:, y0 : y0 + tile, x0 : x0 + tile] += out["hv"][0].cpu().numpy()
                else:
                    aux_acc[0, y0 : y0 + tile, x0 : x0 + tile] += out["dist"][0, 0].cpu().numpy()
                w_acc[y0 : y0 + tile, x0 : x0 + tile] += 1.0

    w_acc = np.maximum(w_acc, 1.0)
    seg_p = (seg_acc / w_acc)[:h, :w]
    cls_p = (cls_acc / w_acc[None, :, :])[:, :h, :w]
    aux = (aux_acc / w_acc[None, :, :])[:, :h, :w]

    if model_kind == "hover":
        return decode_hover_instances(seg_p, aux, cls_p, temperature=temperature)
    p_inst, p_info = postprocess_instances(seg_p, aux[0], cls_p)
    p_cls = {iid: int(meta["class_id"]) for iid, meta in p_info.items()}
    p_conf = {iid: float(meta["confidence"]) for iid, meta in p_info.items()}
    p_prob = {iid: meta["probs"] for iid, meta in p_info.items()}
    return p_inst, p_cls, p_conf, p_prob


def _decode_monusac_row(row: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one MoNuSAC parquet row into (rgb_uint8, gt_inst_map, gt_coarse_type_map)."""
    raw_img = row.image["bytes"] if isinstance(row.image, dict) else row.image
    rgb = np.array(Image.open(io.BytesIO(raw_img)).convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    gt_inst = np.zeros((h, w), dtype=np.int32)
    gt_coarse = np.zeros((h, w), dtype=np.int32)  # 0=bg, 1=Epithelial_Tumour, 2=Immune_Leukocyte

    next_id = 1
    for m_obj, cat_id in zip(row.instances, row.categories):
        cname = MONUSAC_CAT_ID_TO_NAME.get(int(cat_id), "Ambiguous")
        coarse = MONUSAC_TO_COARSE_BIOLOGY.get(cname)
        if coarse is None:
            continue
        m_bytes = m_obj["bytes"] if isinstance(m_obj, dict) else m_obj
        mask = np.array(Image.open(io.BytesIO(m_bytes)), dtype=bool)
        if mask.shape != (h, w) or not mask.any():
            continue
        gt_inst[mask] = next_id
        gt_coarse[mask] = COARSE_TO_IDX[coarse]
        next_id += 1
    return rgb, gt_inst, gt_coarse


def _map_pannuke_preds_to_coarse(
    p_inst: np.ndarray,
    p_cls: dict[int, int],
    p_conf: dict[int, float],
) -> tuple[np.ndarray, dict[int, int], dict[int, float]]:
    """Map PanNuke 5-class predictions onto MoNuSAC's 2 coarse biological super-classes."""
    out_inst = np.zeros_like(p_inst, dtype=np.int32)
    out_cls: dict[int, int] = {}
    out_conf: dict[int, float] = {}
    next_id = 1
    for iid, cid in p_cls.items():
        pname = CANONICAL_NUCLEAR_CLASSES[cid - 1]
        coarse = PANNUKE_TO_COARSE_BIOLOGY.get(pname)
        if coarse not in COARSE_TO_IDX:
            continue
        m = p_inst == iid
        if not m.any():
            continue
        out_inst[m] = next_id
        out_cls[next_id] = COARSE_TO_IDX[coarse]
        out_conf[next_id] = float(p_conf.get(iid, 1.0))
        next_id += 1
    return out_inst, out_cls, out_conf


def _coarse_mpq_for_patch(
    gt_inst: np.ndarray,
    gt_coarse: np.ndarray,
    p_inst: np.ndarray,
    p_cls: dict[int, int],
) -> tuple[float, float, dict[str, float]]:
    """Compute binary PQ and coarse 2-class patch mPQ on one MoNuSAC image."""
    bpq = float(panoptic_quality(gt_inst, p_inst)["pq"])
    per_c: dict[str, float] = {}
    vals: list[float] = []
    for cname, cidx in COARSE_TO_IDX.items():
        g_m = np.where(gt_coarse == cidx, gt_inst, 0)
        p_ids = {k for k, v in p_cls.items() if v == cidx}
        p_m = np.where(np.isin(p_inst, list(p_ids)), p_inst, 0) if p_ids else np.zeros_like(p_inst)
        if (g_m > 0).any() or (p_m > 0).any():
            q = float(panoptic_quality(g_m, p_m)["pq"])
            per_c[cname] = q
            vals.append(q)
    mpq = float(np.mean(vals)) if vals else 0.0
    return mpq, bpq, per_c


def _paired_patient_bootstrap(
    hover_by_pat: dict[str, list[float]],
    h13_by_pat: dict[str, list[float]],
    n_boot: int = 2000,
    seed: int = 4105,
) -> dict[str, Any]:
    pats = sorted(set(hover_by_pat) & set(h13_by_pat))
    diffs = np.array([float(np.mean(hover_by_pat[p]) - np.mean(h13_by_pat[p])) for p in pats], dtype=float)
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_two = float(min(1.0, 2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0))))
    return {
        "n_patients": len(pats),
        "observed_delta_mpq": obs,
        "bootstrap_ci95": [float(lo), float(hi)],
        "p_value_two_sided": p_two,
        "meets_gt_003_and_p_lt_005": bool(obs > 0.03 and p_two < 0.05),
    }


def train_and_freeze_hovernet(epochs: int = 10, batch_size: int = 16, seed: int = 4101) -> dict[str, Any]:
    """Train HoVerPhenotypeNet on PanNuke Fold1 + 90% Fold2; select epoch on 10% Fold2; freeze checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for f in (1, 2):
        build_fold_cache(f, verbose=False)
    f1 = PanNukeFold(1, verify=True)
    f2 = PanNukeFold(2, verify=True)
    tr2_idx, sel_idx = _selection_split(len(f2), seed=42)

    train_items: list[tuple[PanNukeFold, int]] = [(f1, i) for i in range(len(f1))] + [
        (f2, int(i)) for i in tr2_idx
    ]
    val_items: list[tuple[PanNukeFold, int]] = [(f2, int(i)) for i in sel_idx]

    # Rare-class Dead oversampling (3.0x sample weight for patches containing Dead nuclei class == 4)
    sample_weights = np.ones(len(train_items), dtype=np.float64)
    n_dead_patches = 0
    for idx, (fold, i) in enumerate(train_items):
        if (fold.type[i] == 4).any():
            sample_weights[idx] = 3.0
            n_dead_patches += 1

    train_ds = HoVerPanNukeDataset(train_items, train=True, seed=seed)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(train_items),
        replacement=True,
    )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = HoVerPhenotypeNet(
        pretrained=True,
        enable_compartment_head=True,
        enable_boundary_head=True,
    ).to(device)
    cls_weights = compute_class_weights(1, seed=42)
    # Extra emphasis on Dead class (index 4) within effective-number focal loss
    cls_weights = cls_weights.clone()
    cls_weights[4] = cls_weights[4] * 1.5
    focal_cls = ClassBalancedFocalLoss(class_weights=cls_weights, gamma=2.0).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_mpq = -1.0
    best_epoch = -1
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            seg_t = batch["seg"].to(device, non_blocking=True)
            hv_t = batch["hv"].to(device, non_blocking=True)
            cls_t = batch["cls"].to(device, non_blocking=True)
            bnd_t = batch["bnd"].to(device, non_blocking=True)
            comp_t = batch["comp"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x)
                loss = hover_multitask_loss(
                    out, seg_t, hv_t, cls_t, focal_cls_loss=focal_cls, bnd_t=bnd_t, comp_t=comp_t
                )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1
        sched.step()

        # Evaluate on withheld 10% Fold2 selection slice (every 2 epochs + final epoch)
        if ep % 2 == 0 or ep == epochs:
            val_sum = _evaluate_hover_on_pannuke_items(model, val_items, device, max_items=120)
            val_mpq = float(val_sum["mpq_patch_first"])
            dead_pq = float(val_sum["per_class_pq"].get("Dead", 0.0) or 0.0)
            rec = {
                "epoch": ep,
                "train_loss": running_loss / max(n_batches, 1),
                "val_mpq": val_mpq,
                "val_bpq": float(val_sum["binary_pq"]),
                "val_dead_pq": dead_pq,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"  [HoVerNet ep {ep:02d}/{epochs}] loss={rec['train_loss']:.4f} val_mPQ={val_mpq:.4f} val_bPQ={rec['val_bpq']:.4f} Dead={dead_pq:.4f} ({rec['elapsed_sec']}s)")
            if val_mpq > best_mpq:
                best_mpq = val_mpq
                best_epoch = ep
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # Select calibration temperature on withheld 10% Fold2 validation slice
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_temp = 1.0
    best_ece = 1e9
    for temp in (0.8, 1.0, 1.25, 1.5, 2.0):
        s_cal = _evaluate_hover_on_pannuke_items(model, val_items, device, temperature=temp, max_items=100)
        ece = float(s_cal.get("calibration", {}).get("ece", 1.0))
        if ece < best_ece:
            best_ece = ece
            best_temp = temp

    ckpt_path = ARTIFACTS / "p4_h1_1_hovernet.pt"
    torch.save({"model": best_state, "epoch": best_epoch, "temperature": best_temp, "seed": seed}, ckpt_path)
    frozen = {
        "contract_id": "P4-H1.1-FROZEN-LOCKED-TEST-CONFIG",
        "hypothesis_id": "P4-H1.1",
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "HoVerPhenotypeNet(ResNet34 + HV gradient branch + Compartment + Boundary + CB-Focal Dead)",
        "checkpoint": "artifacts/p4_h1_1_hovernet.pt",
        "checkpoint_sha256": sha256_file(ckpt_path),
        "selected_epoch": best_epoch,
        "selected_temperature": best_temp,
        "selection_val_mpq": best_mpq,
        "selection_val_ece": best_ece,
        "n_train_patches": len(train_items),
        "n_dead_oversampled_patches": n_dead_patches,
        "history": history,
    }
    (ARTIFACTS / "p4_h1_1_frozen_config.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return frozen


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Register & validate P4-H1.1 run before training
    _, man_h11 = prepare_registered_run(
        "P4-H1.1",
        seed=4101,
        tuning_datasets=["PANNUKE-FOLD1", "PANNUKE-FOLD2"],
        evaluation_datasets=["MONUSAC-2020-TEST", "PANNUKE-FOLD3"],
        verify_hashes=False,
        model_version="p4-hover-multitask-v1",
        parameter_version="resnet34-hv-cbfocal-ep10",
    )

    frozen = train_and_freeze_hovernet(epochs=10, batch_size=16, seed=4101)

    # Load frozen P4-H1.1 HoVerPhenotypeNet and frozen H1.3 ResNet34 U-Net baseline
    hover_model = HoVerPhenotypeNet(pretrained=False, enable_compartment_head=True, enable_boundary_head=True).to(device)
    hover_ckpt = torch.load(ARTIFACTS / "p4_h1_1_hovernet.pt", map_location=device, weights_only=False)
    hover_model.load_state_dict(hover_ckpt["model"])
    hover_temp = float(hover_ckpt["temperature"])

    h13_frozen = json.loads((ARTIFACTS / "h1_3_frozen_config.json").read_text(encoding="utf-8"))
    h13_cfg = TrainConfig(**h13_frozen["config"])
    h13_model = build_model(h13_cfg.arch, width=h13_cfg.width, pretrained=False).to(device)
    h13_ckpt = torch.load(ARTIFACTS / "h1_3_phenotype_unet.pt", map_location=device, weights_only=False)
    h13_model.load_state_dict(h13_ckpt["model"])

    # 1. Single locked paired evaluation on untouched external MONUSAC-2020-TEST (101 images, 25 patients)
    print("Evaluating frozen HoVerPhenotypeNet vs frozen H1.3 baseline on untouched MONUSAC-2020-TEST...")
    monusac_df = pd.read_parquet(RAW / "monusac_test.parquet")
    hover_pat_mpq: dict[str, list[float]] = {}
    h13_pat_mpq: dict[str, list[float]] = {}
    hover_bpqs: list[float] = []
    h13_bpqs: list[float] = []
    hover_mpqs: list[float] = []
    h13_mpqs: list[float] = []

    # Paired SlideGraph descriptors for P4-H1.2 on untouched MoNuSAC
    gt_tumour_frac: list[float] = []
    pred_tumour_frac: list[float] = []
    gt_immune_frac: list[float] = []
    pred_immune_frac: list[float] = []
    gt_ti_contact: list[float] = []
    pred_ti_contact: list[float] = []

    for idx, row in enumerate(monusac_df.itertuples(index=False)):
        pat = str(row.patient)
        rgb, gt_inst, gt_coarse = _decode_monusac_row(row)
        if not (gt_inst > 0).any():
            continue

        hp_inst, hp_cls, hp_conf, hp_prob = _predict_tiled_image(rgb, hover_model, "hover", device, temperature=hover_temp)
        bp_inst, bp_cls, bp_conf, _ = _predict_tiled_image(rgb, h13_model, "h13", device)

        hp_c_inst, hp_c_cls, hp_c_conf = _map_pannuke_preds_to_coarse(hp_inst, hp_cls, hp_conf)
        bp_c_inst, bp_c_cls, _ = _map_pannuke_preds_to_coarse(bp_inst, bp_cls, bp_conf)

        h_mpq, h_bpq, _ = _coarse_mpq_for_patch(gt_inst, gt_coarse, hp_c_inst, hp_c_cls)
        b_mpq, b_bpq, _ = _coarse_mpq_for_patch(gt_inst, gt_coarse, bp_c_inst, bp_c_cls)

        hover_pat_mpq.setdefault(pat, []).append(h_mpq)
        h13_pat_mpq.setdefault(pat, []).append(b_mpq)
        hover_mpqs.append(h_mpq)
        h13_mpqs.append(b_mpq)
        hover_bpqs.append(h_bpq)
        h13_bpqs.append(b_bpq)

        # Build GT and predicted SlideGraphs for P4-H1.2 spatial fidelity
        gt_cls_map = {int(iid): (1 if int(gt_coarse[gt_inst == iid][0]) == 1 else 2) for iid in np.unique(gt_inst) if iid > 0}
        gt_sg = build_slide_graph_from_instances(
            slide_id=f"MONUSAC_{idx}",
            patient_key=pat,
            inst_map=gt_inst,
            cls_map=gt_cls_map,
            conf_map={k: 1.0 for k in gt_cls_map},
            prob_map={},
            class_names=("Neoplastic", "Inflammatory"),
            mpp=None,
        )
        pred_sg = build_slide_graph_from_instances(
            slide_id=f"MONUSAC_{idx}",
            patient_key=pat,
            inst_map=hp_inst,
            cls_map=hp_cls,
            conf_map=hp_conf,
            prob_map=hp_prob,
            class_names=CANONICAL_NUCLEAR_CLASSES,
            mpp=None,
        )
        gd = gt_sg.aggregated_descriptors
        pd_d = pred_sg.aggregated_descriptors
        if gd.get("frac_tumour") is not None and pd_d.get("frac_tumour") is not None:
            gt_tumour_frac.append(float(gd["frac_tumour"]))
            pred_tumour_frac.append(float(pd_d["frac_tumour"]))
            gt_immune_frac.append(float(gd["frac_immune"]))
            pred_immune_frac.append(float(pd_d["frac_immune"]))
        if gd.get("tumour_immune_contact_fraction") is not None and pd_d.get("tumour_immune_contact_fraction") is not None:
            gt_ti_contact.append(float(gd["tumour_immune_contact_fraction"]))
            pred_ti_contact.append(float(pd_d["tumour_immune_contact_fraction"]))

    paired_monusac = _paired_patient_bootstrap(hover_pat_mpq, h13_pat_mpq)

    # 2. Read-only historical regression tracking on PANNUKE-FOLD3 (strictly non-gating)
    print("Logging read-only historical regression metrics on PANNUKE-FOLD3...")
    build_fold_cache(3, verbose=False)
    f3 = PanNukeFold(3, verify=True)
    f3_items = [(f3, i) for i in range(len(f3))]
    f3_hover = _evaluate_hover_on_pannuke_items(hover_model, f3_items, device, temperature=hover_temp, max_items=600)
    f3_ece = float(f3_hover.get("calibration", {}).get("ece", 1.0))

    c1_monusac = bool(paired_monusac["meets_gt_003_and_p_lt_005"])
    c2_ece = bool(f3_ece <= 0.05)
    h11_verdict = "PASSED" if (c1_monusac and c2_ece) else "FAILED"

    h11_report = {
        "stage": "4.1-P4-102-104-107",
        "hypothesis_id": "P4-H1.1",
        "run_id": man_h11.run_id,
        "frozen_config": frozen,
        "untouched_external_monusac_test": {
            "n_images_evaluated": len(hover_mpqs),
            "n_patients": paired_monusac["n_patients"],
            "hovernet_mean_coarse_mpq": float(np.mean(hover_mpqs)),
            "h1_3_baseline_mean_coarse_mpq": float(np.mean(h13_mpqs)),
            "hovernet_mean_bpq": float(np.mean(hover_bpqs)),
            "h1_3_baseline_mean_bpq": float(np.mean(h13_bpqs)),
            "paired_patient_bootstrap": paired_monusac,
        },
        "historical_frozen_reference_pannuke_fold3_sample600": {
            "role": "HISTORICAL_FROZEN_REFERENCE_NON_GATING",
            "hovernet_mpq_patch_first": float(f3_hover["mpq_patch_first"]),
            "hovernet_binary_pq": float(f3_hover["binary_pq"]),
            "hovernet_mean_aji": float(f3_hover["mean_aji"]),
            "hovernet_per_class_pq": f3_hover["per_class_pq"],
            "hovernet_ece": f3_ece,
            "h1_3_frozen_anchor_mpq": 0.41119375493906346,
            "h1_3_frozen_anchor_dead_pq": 0.073,
        },
        "acceptance_gate": {
            "criterion_1_monusac_delta_mpq_gt_003_p_lt_005": c1_monusac,
            "criterion_2_ece_le_005": c2_ece,
            "observed_delta_mpq": paired_monusac["observed_delta_mpq"],
            "observed_p_value": paired_monusac["p_value_two_sided"],
            "observed_ece": f3_ece,
            "verdict": h11_verdict,
        },
        "verdict": h11_verdict,
    }
    (ARTIFACTS / "p4_h1_1_report.json").write_text(json.dumps(h11_report, indent=2) + "\n", encoding="utf-8")
    save_run_manifest(man_h11, metrics=h11_report["acceptance_gate"], status=h11_verdict)

    # 3. P4-H1.2 SlideGraph spatial fidelity, adaptive tile sampling ICC, and MPP audit
    _, man_h12 = prepare_registered_run(
        "P4-H1.2",
        seed=4102,
        evaluation_datasets=["MONUSAC-2020-TEST"],
        verify_hashes=False,
        model_version="p4-slidegraph-v1",
        parameter_version="hovernet-delaunay-60px",
    )
    r_tumour = float(pearsonr(gt_tumour_frac, pred_tumour_frac).statistic) if len(gt_tumour_frac) >= 5 else 0.0
    r_immune = float(pearsonr(gt_immune_frac, pred_immune_frac).statistic) if len(gt_immune_frac) >= 5 else 0.0
    r_contact = float(pearsonr(gt_ti_contact, pred_ti_contact).statistic) if len(gt_ti_contact) >= 5 else 0.0
    mean_r = float(np.mean([r_tumour, r_immune, r_contact]))

    mpp_audit = audit_tcga_luad_mpp_status()
    uncal_violations = 0 if mpp_audit["unit_policy_enforced"] == MeasurementUnitSpace.PIXEL_SPACE_ONLY.value else 1
    adaptive_sampling = estimate_required_tiles_for_icc(single_tile_icc=0.18, target_icc=0.75, max_tiles=256)

    h12_c1 = bool(mean_r >= 0.60)
    h12_c2 = bool(uncal_violations == 0)
    h12_verdict = "PASSED" if (h12_c1 and h12_c2) else "FAILED"
    h12_report = {
        "stage": "4.1E-G-P4-105-106-107",
        "hypothesis_id": "P4-H1.2",
        "run_id": man_h12.run_id,
        "monusac_gt_slidegraph_agreement": {
            "n_images_composition": len(gt_tumour_frac),
            "n_images_contact": len(gt_ti_contact),
            "pearson_r_tumour_fraction": r_tumour,
            "pearson_r_immune_fraction": r_immune,
            "pearson_r_tumour_immune_contact": r_contact,
            "mean_spatial_pearson_r": mean_r,
        },
        "adaptive_tile_sampling_prophecy": adaptive_sampling,
        "tcga_luad_mpp_calibration_audit": mpp_audit,
        "acceptance_gate": {
            "criterion_1_gt_spatial_mean_r_ge_060": h12_c1,
            "criterion_2_zero_uncalibrated_micron_violations": h12_c2,
            "mean_spatial_pearson_r": mean_r,
            "uncalibrated_micron_violations": uncal_violations,
            "verdict": h12_verdict,
        },
        "verdict": h12_verdict,
    }
    (ARTIFACTS / "p4_h1_2_slidegraph_report.json").write_text(json.dumps(h12_report, indent=2) + "\n", encoding="utf-8")
    save_run_manifest(man_h12, metrics=h12_report["acceptance_gate"], status=h12_verdict)

    print(json.dumps({
        "P4-H1.1": h11_report["acceptance_gate"],
        "P4-H1.1_monusac": h11_report["untouched_external_monusac_test"],
        "P4-H1.1_fold3_ref": {
            "mpq": f3_hover["mpq_patch_first"],
            "bpq": f3_hover["binary_pq"],
            "dead_pq": f3_hover["per_class_pq"].get("Dead"),
        },
        "P4-H1.2": h12_report["acceptance_gate"],
    }, indent=2))


if __name__ == "__main__":
    main()
