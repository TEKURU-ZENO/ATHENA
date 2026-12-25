"""ATHENA WS1 Stage 3.1C (H1.2): PanNuke 5-class nuclear phenotyping data layer.

Decodes the RationAI/PanNuke HuggingFace parquet folds into dense per-patch arrays and
caches them as .npy memmaps so training does not re-decode ~64k instance PNG masks per epoch.

Per-patch tensors produced:
  image     uint8  (256, 256, 3)   H&E RGB
  inst_map  uint16 (256, 256)      instance ids, 0 = background
  type_map  uint8  (256, 256)      0 = background, 1..5 = PanNuke class + 1
  tissue    uint8  ()              PanNuke tissue index (10 = Lung)

Dataset boundaries (registered in configs/hypotheses/H1.2.yaml) are enforced by the caller:
  fold1 BENCHMARK_TRAIN (no evaluation), fold2 BENCHMARK_TRAIN (tuning + model selection),
  fold3 BENCHMARK_TEST  (single locked evaluation, no tuning, no model selection).

PanNuke is CC-BY-NC-SA-4.0 and is a pathology phenotyping benchmark only. It is never merged
into the TCGA-LUAD survival cohort; the role safeguard lives in the WS1 dataset contract.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"

PANNUKE_CLASSES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
# type_map encoding: 0 background, then PANNUKE_CLASSES in order at 1..5
TYPE_NAMES = ["Background", *PANNUKE_CLASSES]
N_TYPES = len(TYPE_NAMES)

PANNUKE_TISSUES = [
    "Adrenal Gland", "Bile Duct", "Bladder", "Breast", "Cervix", "Colon", "Esophagus",
    "Head & Neck", "Kidney", "Liver", "Lung", "Ovarian", "Pancreatic", "Prostate",
    "Skin", "Stomach", "Testis", "Thyroid", "Uterus",
]
LUNG_TISSUE_INDEX = PANNUKE_TISSUES.index("Lung")  # 10

PATCH_HW = 256

FOLD_FILES = {
    1: RAW / "pannuke_fold1.parquet",
    2: RAW / "pannuke_fold2.parquet",
    3: RAW / "pannuke_fold3.parquet",
}

# SHA-256 digests registered in configs/hypotheses/H1.2.yaml. Verified before any cache build.
FOLD_SHA256 = {
    1: "84428c1abae5015baf6b324f4927fe8558bbb6610137eb047a335aae7d040f25",
    2: "a779daf86cd3ebd25e885e50ec131b7d05e53ad3a6ada21e387d4bc2f9d2b3d8",
    3: "5684f09517e81ff18e570608a54741e4e6715a93cbe08e32dbec3d60513457a0",
}

CACHE_DIR = PROCESSED / "pannuke_cache"


class PanNukeIntegrityError(RuntimeError):
    """Raised when a PanNuke fold file does not match its registered SHA-256."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_fold(fold: int) -> str:
    """Verify a fold parquet against the SHA-256 registered in the hypothesis spec."""
    path = FOLD_FILES[fold]
    if not path.exists():
        raise FileNotFoundError(f"PanNuke fold{fold} parquet missing: {path}")
    digest = sha256_file(path)
    expected = FOLD_SHA256[fold]
    if digest != expected:
        raise PanNukeIntegrityError(
            f"PanNuke fold{fold} SHA-256 mismatch: expected {expected}, got {digest}"
        )
    return digest


def _decode_patch(row_image: bytes, inst_blobs: list[bytes], categories: list[int]) -> tuple[
    np.ndarray, np.ndarray, np.ndarray
]:
    """Decode one parquet row into (image, inst_map, type_map).

    Instance masks are painted in ascending area order so that when two annotation masks
    overlap, the smaller nucleus stays visible rather than being swallowed by a larger one.
    """
    image = np.asarray(Image.open(io.BytesIO(row_image)).convert("RGB"), dtype=np.uint8)
    inst_map = np.zeros((PATCH_HW, PATCH_HW), dtype=np.uint16)
    type_map = np.zeros((PATCH_HW, PATCH_HW), dtype=np.uint8)

    decoded: list[tuple[int, np.ndarray, int]] = []
    for blob, cat in zip(inst_blobs, categories):
        mask = np.asarray(Image.open(io.BytesIO(blob)), dtype=bool)
        area = int(mask.sum())
        if area == 0:
            continue
        decoded.append((area, mask, int(cat)))

    # Largest first, so smaller nuclei overwrite and survive.
    decoded.sort(key=lambda t: -t[0])
    next_id = 1
    for _area, mask, cat in decoded:
        inst_map[mask] = next_id
        type_map[mask] = cat + 1  # shift: 0 reserved for background
        next_id += 1

    return image, inst_map, type_map


def build_fold_cache(fold: int, force: bool = False, verbose: bool = True) -> dict[str, Any]:
    """Decode a PanNuke fold to .npy caches. Returns a summary dict with per-class counts."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / f"fold{fold}_meta.json"
    img_path = CACHE_DIR / f"fold{fold}_images.npy"
    inst_path = CACHE_DIR / f"fold{fold}_inst.npy"
    type_path = CACHE_DIR / f"fold{fold}_type.npy"
    tissue_path = CACHE_DIR / f"fold{fold}_tissue.npy"

    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if all(p.exists() for p in (img_path, inst_path, type_path, tissue_path)):
            if verbose:
                print(f"[pannuke] fold{fold} cache present ({meta['n_patches']} patches)")
            return meta

    import pyarrow.parquet as pq

    digest = verify_fold(fold)
    pf = pq.ParquetFile(FOLD_FILES[fold])
    n = pf.metadata.num_rows

    images = np.lib.format.open_memmap(img_path, mode="w+", dtype=np.uint8, shape=(n, PATCH_HW, PATCH_HW, 3))
    insts = np.lib.format.open_memmap(inst_path, mode="w+", dtype=np.uint16, shape=(n, PATCH_HW, PATCH_HW))
    types = np.lib.format.open_memmap(type_path, mode="w+", dtype=np.uint8, shape=(n, PATCH_HW, PATCH_HW))
    tissues = np.zeros(n, dtype=np.uint8)

    class_counts = {c: 0 for c in PANNUKE_CLASSES}
    total_nuclei = 0
    idx = 0
    for batch in pf.iter_batches(batch_size=64):
        imgs = batch["image"].to_pylist()
        inst_col = batch["instances"].to_pylist()
        cat_col = batch["categories"].to_pylist()
        tis_col = batch["tissue"].to_pylist()
        for im, inst_blobs, cats, tis in zip(imgs, inst_col, cat_col, tis_col):
            blobs = [d["bytes"] for d in inst_blobs]
            image, inst_map, type_map = _decode_patch(im["bytes"], blobs, cats)
            images[idx] = image
            insts[idx] = inst_map
            types[idx] = type_map
            tissues[idx] = int(tis)
            n_inst = int(inst_map.max())
            total_nuclei += n_inst
            for c in cats:
                class_counts[PANNUKE_CLASSES[int(c)]] += 1
            idx += 1
        if verbose and idx % 512 == 0:
            print(f"[pannuke] fold{fold}: {idx}/{n}")

    images.flush()
    insts.flush()
    types.flush()
    np.save(tissue_path, tissues)

    meta = {
        "fold": fold,
        "parquet_sha256": digest,
        # Digests of the arrays actually read during training and the locked test. The parquet
        # digest alone does not cover these, and they are what the model sees.
        "cache_sha256": {
            "images": sha256_file(img_path),
            "inst": sha256_file(inst_path),
            "type": sha256_file(type_path),
            "tissue": sha256_file(tissue_path),
        },
        "n_patches": int(n),
        "instances_painted": int(total_nuclei),
        "annotated_instances": int(sum(class_counts.values())),
        "class_instance_counts_annotated": class_counts,
        "n_lung_patches": int((tissues == LUNG_TISSUE_INDEX).sum()),
        "lung_tissue_index": LUNG_TISSUE_INDEX,
        "patch_hw": PATCH_HW,
        "type_map_encoding": {str(i): nm for i, nm in enumerate(TYPE_NAMES)},
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"[pannuke] fold{fold} cached: {meta}")
    return meta


class PanNukeFold:
    """Memory-mapped accessor over one cached PanNuke fold.

    Pass `verify=True` to re-hash the cached arrays against the digests recorded at build time.
    It is off by default because hashing ~1 GB per fold would dominate an epoch, but the locked
    evaluation turns it on.
    """

    def __init__(self, fold: int, verify: bool = False):
        self.fold = fold
        meta_path = CACHE_DIR / f"fold{fold}_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"fold{fold} cache absent; run build_fold_cache({fold}) first")
        self.meta = json.loads(meta_path.read_text())
        if verify:
            self.verify_cache()
        self.images = np.load(CACHE_DIR / f"fold{fold}_images.npy", mmap_mode="r")
        self.inst = np.load(CACHE_DIR / f"fold{fold}_inst.npy", mmap_mode="r")
        self.type = np.load(CACHE_DIR / f"fold{fold}_type.npy", mmap_mode="r")
        self.tissue = np.load(CACHE_DIR / f"fold{fold}_tissue.npy")

    def __len__(self) -> int:
        return int(self.meta["n_patches"])

    def lung_indices(self) -> np.ndarray:
        return np.flatnonzero(self.tissue == LUNG_TISSUE_INDEX)

    def verify_cache(self) -> dict[str, str]:
        """Re-hash the cached arrays against the digests recorded when the cache was built."""
        recorded = self.meta.get("cache_sha256")
        if not recorded:
            raise PanNukeIntegrityError(
                f"fold{self.fold} cache predates digest recording; rebuild with "
                f"build_fold_cache({self.fold}, force=True)"
            )
        names = {"images": f"fold{self.fold}_images.npy", "inst": f"fold{self.fold}_inst.npy",
                 "type": f"fold{self.fold}_type.npy", "tissue": f"fold{self.fold}_tissue.npy"}
        actual: dict[str, str] = {}
        for key, fname in names.items():
            actual[key] = sha256_file(CACHE_DIR / fname)
            if actual[key] != recorded[key]:
                raise PanNukeIntegrityError(
                    f"fold{self.fold} cache file {fname} digest mismatch: "
                    f"expected {recorded[key]}, got {actual[key]}"
                )
        return actual

    def __repr__(self) -> str:
        return f"PanNukeFold(fold={self.fold}, n={len(self)}, lung={len(self.lung_indices())})"


def normalized_distance_map(inst_map: np.ndarray) -> np.ndarray:
    """Per-instance distance transform scaled to [0, 1] within each nucleus.

    Used as the watershed-marker regression target: interior pixels approach 1, boundary
    pixels approach 0, so touching nuclei stay separable without a direction-vector head.
    """
    from scipy import ndimage as ndi

    out = np.zeros(inst_map.shape, dtype=np.float32)
    if inst_map.max() == 0:
        return out
    objects = ndi.find_objects(inst_map.astype(np.int32))
    for i, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        # Pad by 1 so the distance transform sees a background border on every side.
        sub = (inst_map[sl] == i)
        padded = np.pad(sub, 1, mode="constant", constant_values=False)
        dist = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
        peak = dist.max()
        if peak > 0:
            out[sl] = np.maximum(out[sl], (dist / peak).astype(np.float32))
    return out
