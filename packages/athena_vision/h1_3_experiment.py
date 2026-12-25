"""ATHENA WS1 Stage 3.1D (P3-105): H1.3 SOTA-anchored phenotyping on the published protocol.

What changes from H1.2, and why
-------------------------------
H1.2 trained on fold1 alone and tested on fold3, which is NOT the protocol the published PanNuke
numbers come from. HoVer-Net's mPQ of 0.4629 is an average over three splits in which TWO folds
train and one tests. Comparing a one-fold model against a two-fold published figure understates the
architecture by roughly a third of the available training data, so H1.2's 0.4117 was never a
like-for-like reading against 0.4629.

H1.3 uses the published arrangement: fold1 plus most of fold2 train, and fold3 is the single locked
test. Epoch selection needs a held-out split that is not fold3, so a patch-disjoint 10% slice of
fold2 is withheld from training and used for selection only. That costs a little training data and
keeps the locked test genuinely locked.

The registered threshold is a NON-INFERIORITY margin, not a target to be exceeded: mPQ >= 0.44,
which is 5% relative below the published 0.4629. Non-inferiority to state of the art is the
strongest claim this compute budget supports honestly, and it was fixed in H1.3.yaml before this
module ran.

Nothing about fold3 handling is relaxed. The checkpoint digest and epoch are still verified against
the frozen config before a single fold3 pixel is read.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .h1_2_experiment import (
    ARTIFACTS,
    PanNukePatches,
    TrainConfig,
    _pretraining_provenance,
    _sha256_file,
    compute_class_weights,
    evaluate_fold,
)
from .pannuke_data import PanNukeFold, build_fold_cache
from .phenotype_metrics import PhenotypeEvaluator  # noqa: F401  (re-export for runners)
from .phenotype_model import PhenotypeLoss, build_model

HYPOTHESIS_ID = "H1.3"
STAGE = "3.1D-P3-105"
PRIMARY_METRIC = "mpq"

# Fixed in configs/hypotheses/H1.3.yaml before training. Repeated here so the code and the
# registry cannot silently disagree; the runner asserts they match.
REGISTERED_MPQ_THRESHOLD = 0.44
REGISTERED_ICC_THRESHOLD = 0.85
REGISTERED_CROSS_STAIN_THRESHOLD = 0.80

LITERATURE_REFERENCE = {
    "hovernet_pannuke_mpq": 0.4629,
    "hovernet_pannuke_bpq": 0.6596,
    "source": "Gamper et al. PanNuke / Graham et al. HoVer-Net published benchmark values",
    "protocol_note": (
        "Published values average over three 2-fold-train / 1-fold-test splits. H1.3 matches that "
        "arrangement; H1.2 did not, which is why its 0.4117 was not a like-for-like comparison."
    ),
    "non_inferiority_margin": (
        "threshold 0.44 = 0.4629 x 0.95, a 5% relative non-inferiority margin registered before "
        "training. Exceeding published SOTA is neither claimed nor required."
    ),
}

SELECTION_FRACTION = 0.10


def _selection_split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Patch-disjoint split of fold2 into (training part, selection part)."""
    rng = np.random.default_rng(seed * 7919 + 13)
    perm = rng.permutation(n)
    n_sel = int(round(n * SELECTION_FRACTION))
    return perm[n_sel:], perm[:n_sel]


def train_h1_3(cfg: TrainConfig | None = None, out_dir: Path | None = None,
               epochs: int | None = None) -> dict[str, Any]:
    """Train on fold1 + 90% of fold2; select the epoch on the withheld 10%. fold3 untouched."""
    import dataclasses
    cfg = cfg or TrainConfig()
    if epochs is not None:
        cfg = dataclasses.replace(cfg, epochs=int(epochs))
    out_dir = out_dir or ARTIFACTS
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for f in (1, 2):
        build_fold_cache(f, verbose=False)

    f2 = PanNukeFold(2, verify=True)
    tr2_idx, sel_idx = _selection_split(len(f2), cfg.seed)
    assert not (set(tr2_idx.tolist()) & set(sel_idx.tolist())), "fold2 selection split overlaps"

    ds = ConcatDataset([
        PanNukePatches(1, train=True, cfg=cfg),
        PanNukePatches(2, train=True, cfg=cfg, indices=tr2_idx),
    ])
    loader = DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True,
    )

    model = build_model(cfg.arch, width=cfg.width, pretrained=cfg.pretrained).to(device)
    weights = compute_class_weights(1, seed=cfg.seed)
    lossfn = PhenotypeLoss(class_weights=weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and device.type == "cuda"))

    print(f"[H1.3] device={device} train={len(ds)} (fold1 {len(PanNukeFold(1))} + fold2 "
          f"{len(tr2_idx)}) selection={len(sel_idx)} class_weights={[round(float(w), 3) for w in weights]}",
          flush=True)

    history: list[dict[str, Any]] = []
    best = {"mpq": -1.0, "epoch": -1}
    ckpt = out_dir / "h1_3_phenotype_unet.pt"

    for ep in range(1, cfg.epochs + 1):
        model.train()
        for d in ds.datasets:
            if hasattr(d, "set_epoch"):
                d.set_epoch(ep)
        tot, nb, t0 = 0.0, 0, time.time()
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            tgt = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "image"}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cfg.amp and device.type == "cuda")):
                out = model(img)
                losses = lossfn(out, tgt)
            scaler.scale(losses["total"]).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(losses["total"].detach())
            nb += 1
        sched.step()
        rec: dict[str, Any] = {"epoch": ep, "loss": tot / max(nb, 1), "seconds": time.time() - t0}

        if ep % cfg.val_every == 0 or ep == cfg.epochs:
            sel = evaluate_fold(model, 2, device, cfg, tag=f"sel-ep{ep}", indices=sel_idx)
            o = sel["overall"]
            rec.update({
                "sel_mpq": o["mpq_patch_first"],
                "sel_bpq": o["binary_pq"],
                "sel_mcf1": o["multiclass_detection"]["f1"],
            })
            if o["mpq_patch_first"] > best["mpq"]:
                best = {"mpq": o["mpq_patch_first"], "epoch": ep}
                torch.save({"model": model.state_dict(), "epoch": ep,
                            "config": dataclasses.asdict(cfg)}, ckpt)
            print(f"[H1.3] ep{ep:02d} loss={rec['loss']:.4f} sel_mPQ={rec['sel_mpq']:.4f} "
                  f"sel_bPQ={rec['sel_bpq']:.4f} ({rec['seconds']:.1f}s)", flush=True)
        else:
            print(f"[H1.3] ep{ep:02d} loss={rec['loss']:.4f} ({rec['seconds']:.1f}s)", flush=True)
        history.append(rec)

    (out_dir / "h1_3_training_history.json").write_text(json.dumps(history, indent=2, default=float))

    report = {
        "stage": STAGE,
        "hypothesis_id": HYPOTHESIS_ID,
        "phase": "TRAIN_AND_SELECT",
        "test_fold3_opened": False,
        "protocol": (
            "fold1 + 90% of fold2 train; the withheld patch-disjoint 10% of fold2 selects the "
            "epoch. This matches the published PanNuke 2-fold-train arrangement that the "
            "HoVer-Net reference values come from."
        ),
        "config": dataclasses.asdict(cfg),
        "class_weights": [float(w) for w in weights],
        "selected_epoch": best["epoch"],
        "selection_metric": "mpq_patch_first on the withheld 10% of fold2",
        "selection_mpq": best["mpq"],
        "n_train_patches": len(ds),
        "n_selection_patches": int(len(sel_idx)),
        "history": history,
        "literature_reference": LITERATURE_REFERENCE,
    }
    (out_dir / "h1_3_validation_report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def freeze_h1_3_config(out_dir: Path | None = None) -> dict[str, Any]:
    """Freeze the locked-test configuration BEFORE fold3 is read."""
    out_dir = out_dir or ARTIFACTS
    vp = out_dir / "h1_3_validation_report.json"
    if not vp.exists():
        raise FileNotFoundError("run train_h1_3 before freezing")
    val = json.loads(vp.read_text())
    ckpt = out_dir / "h1_3_phenotype_unet.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint missing: {ckpt}")

    frozen = {
        "contract_id": "H1.3-FROZEN-LOCKED-TEST-CONFIG",
        "hypothesis_id": HYPOTHESIS_ID,
        "stage": STAGE,
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": "artifacts/h1_3_phenotype_unet.pt",
        "checkpoint_sha256": _sha256_file(ckpt),
        "pretraining": _pretraining_provenance(val["config"]),
        "selected_epoch": val["selected_epoch"],
        "config": val["config"],
        "primary_metric": PRIMARY_METRIC,
        "registered_thresholds": {
            "multiclass_phenotype_pq": REGISTERED_MPQ_THRESHOLD,
            "slide_mean_contact_icc_k": REGISTERED_ICC_THRESHOLD,
            "cross_stain_contact_pearson_r": REGISTERED_CROSS_STAIN_THRESHOLD,
        },
        "selection_mpq_fold2_withheld": val["selection_mpq"],
        "locked_test_policy": "ONE evaluation on PanNuke fold3; no tuning, no reselection.",
        "literature_reference": LITERATURE_REFERENCE,
    }
    (out_dir / "h1_3_frozen_config.json").write_text(json.dumps(frozen, indent=2, default=float))
    return frozen


def run_h1_3_locked_test(out_dir: Path | None = None,
                         allow_retest: bool = False) -> dict[str, Any]:
    """The single fold3 evaluation for H1.3."""
    out_dir = out_dir or ARTIFACTS
    fp = out_dir / "h1_3_frozen_config.json"
    if not fp.exists():
        raise FileNotFoundError("freeze the H1.3 configuration before reading fold3")
    frozen = json.loads(fp.read_text())

    report_path = out_dir / "h1_3_report.json"
    if report_path.exists() and not allow_retest:
        raise RuntimeError(
            "H1.3 locked fold3 result already exists; re-running it would be a second read of a "
            "BENCHMARK_TEST split. Delete the artifact deliberately if a re-run is truly intended."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = TrainConfig(**frozen["config"])
    ckpt = out_dir / "h1_3_phenotype_unet.pt"

    expected = frozen.get("checkpoint_sha256")
    if not expected:
        raise RuntimeError("frozen config carries no checkpoint_sha256; re-freeze")
    actual = _sha256_file(ckpt)
    if actual != expected:
        raise RuntimeError(f"checkpoint changed since freeze: expected {expected}, got {actual}")

    model = build_model(cfg.arch, width=cfg.width, pretrained=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if int(state.get("epoch", -1)) != int(frozen["selected_epoch"]):
        raise RuntimeError(
            f"checkpoint epoch {state.get('epoch')} != frozen selected_epoch "
            f"{frozen['selected_epoch']}"
        )
    model.load_state_dict(state["model"])

    build_fold_cache(3, verbose=False)
    PanNukeFold(3, verify=True).verify_cache()

    print("[H1.3] LOCKED TEST on PanNuke fold3 (single evaluation)", flush=True)
    test = evaluate_fold(model, 3, device, cfg, tag="fold3-locked")

    mpq = float(test["overall"]["mpq_patch_first"])
    gate = {
        "primary_metric": "mpq_patch_first",
        "primary_value": mpq,
        "registered_threshold": REGISTERED_MPQ_THRESHOLD,
        "multiclass_phenotype_pq_ge_threshold": bool(mpq >= REGISTERED_MPQ_THRESHOLD),
        "secondary_binary_pq": test["overall"]["binary_pq"],
        "secondary_multiclass_detection_f1": test["overall"]["multiclass_detection"]["f1"],
        "secondary_mean_aji": test["overall"]["mean_aji"],
        "h1_2_locked_mpq_for_contrast": 0.4117390236691467,
        "literature_reference": LITERATURE_REFERENCE,
    }

    report = {
        "stage": STAGE,
        "hypothesis_id": HYPOTHESIS_ID,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_config": frozen,
        "locked_test_fold3": test,
        "h1_3_phenotype_gate": gate,
    }
    report_path.write_text(json.dumps(report, indent=2, default=float))
    return report
