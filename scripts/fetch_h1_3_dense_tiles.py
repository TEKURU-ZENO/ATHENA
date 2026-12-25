"""Stage 3.1D (P3-105): expand TCGA-LUAD WSI sampling from 6 to 24 full-resolution tiles/slide.

Why this exists
---------------
H1.2 failed its second registered criterion with a cross-tile Pearson r of 0.438 against a 0.85
threshold, measured as a 3-vs-3 split-half over 6 tiles per slide. A split-half over 3 tiles
estimates the reliability of a 3-tile mean, which is a property of the SAMPLING DESIGN as much as
of the representation: local spatial descriptors such as neoplastic-immune contact are genuinely
heterogeneous within a tumour, so three tiles cannot characterise a slide however good the model.

Denser sampling lets the successor hypothesis (H1.3) ask the answerable question instead: what is
the per-tile reliability, and how many tiles does a stable slide-level estimate require? That is
a Spearman-Brown / ICC question and it needs more than six tiles per slide to estimate at all.

Guarantees
----------
* Existing tiles are never re-fetched, moved or renamed. The 1,014 tiles behind the H1.1 and H1.2
  results stay byte-identical, so every published number remains reproducible and the 3-vs-3
  comparison against v2.4 stays valid.
* New tile coordinates are drawn with a seed derived from `file_id + ":p3-105-dense"`, distinct
  from Phase 2's 3-tile seed and Phase 2.4's 6-tile seed, so the three samples are nested and
  deterministic rather than overlapping by accident.
* Same tissue filter as Phase 2.4 (>= 85% tissue in the thumbnail block) and the same maximum
  DeepZoom level, so new tiles are native magnification like the originals.
* Every tile is SHA-256 hashed into the manifest.

Public GDC data only; no patient identifiers leave this machine.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
FULLRES = RAW / "wsi_fullres_tiles"

TARGET_TILES_PER_SLIDE = 24
SEED_TAG = ":p3-105-dense"
TISSUE_FRACTION_MIN = 0.85


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _tissue_mask(img: Image.Image) -> np.ndarray:
    """Same heuristic as Phase 2.4: non-white, non-black pixels count as tissue."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    grey = a.mean(axis=2)
    sat = a.max(axis=2) - a.min(axis=2)
    return ((grey < 0.88) & (grey > 0.10) | (sat > 0.12)).astype(np.float32)


def _densify_slide(args: tuple[str, list[dict[str, Any]], dict[str, Any]]) -> list[dict[str, Any]]:
    sub_id, existing, thumb = args
    if not existing:
        return []
    fid = existing[0]["file_id"]
    out = list(existing)
    if len(out) >= TARGET_TILES_PER_SLIDE:
        return out

    have = {(int(r["tile_x"]), int(r["tile_y"])) for r in existing if "error" not in r}
    try:
        meta = requests.get(f"https://api.gdc.cancer.gov/tile/metadata/{fid}", timeout=45).json()
        W, H, ts = int(meta["Width"]), int(meta["Height"]), int(meta["TileSize"])
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] {sub_id}: metadata {exc}", flush=True)
        return out

    max_level = int(math.ceil(math.log2(max(W, H))))
    thumb_rel = (thumb or {}).get("tile_path")
    if not thumb_rel or not (ROOT / thumb_rel).exists():
        print(f"  [skip] {sub_id}: no thumbnail for tissue filter", flush=True)
        return out

    thumb_level = int((thumb or {}).get("level", 8))
    scale = 2 ** (max_level - thumb_level)
    mask = _tissue_mask(Image.open(ROOT / thumb_rel))
    block = max(1, ts // scale)
    n_tx, n_ty = math.ceil(W / ts), math.ceil(H / ts)

    candidates: list[tuple[int, int]] = []
    for ty in range(n_ty):
        for tx in range(n_tx):
            if (tx, ty) in have:
                continue
            sub = mask[ty * block:(ty + 1) * block, tx * block:(tx + 1) * block]
            if sub.size and sub.mean() >= TISSUE_FRACTION_MIN:
                candidates.append((tx, ty))

    need = TARGET_TILES_PER_SLIDE - len(out)
    if not candidates or need <= 0:
        return out

    rng = np.random.default_rng(int(sha256_bytes((fid + SEED_TAG).encode())[:8], 16))
    idx = rng.choice(len(candidates), size=min(need, len(candidates)), replace=False)
    for i in idx:
        tx, ty = candidates[int(i)]
        path = FULLRES / f"{sub_id}_{fid[:8]}_L{max_level}_{tx}_{ty}.png"
        if not path.exists():
            try:
                r = requests.get(
                    f"https://api.gdc.cancer.gov/tile/{fid}?level={max_level}&x={tx}&y={ty}",
                    timeout=60,
                )
                if r.status_code != 200 or not r.headers.get("Content-Type", "").startswith("image"):
                    continue
                path.write_bytes(r.content)
            except Exception:  # noqa: BLE001
                continue
        b = path.read_bytes()
        out.append({
            "submitter_id": sub_id, "file_id": fid, "slide_width_px": W, "slide_height_px": H,
            "deepzoom_level": max_level, "tile_x": tx, "tile_y": ty, "tile_size": ts,
            "tile_path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_bytes(b), "microns_per_pixel": None,
            "sampling_wave": "p3-105-dense",
        })
    return out


def main() -> int:
    src = MANIFESTS / "wsi_fullres_tiles_manifest.json"
    tiles = json.loads(src.read_text(encoding="utf-8"))
    thumbs = {
        r["submitter_id"]: r
        for r in json.loads((MANIFESTS / "wsi_tiles_manifest.json").read_text(encoding="utf-8"))
    }

    by_slide: dict[str, list[dict[str, Any]]] = {}
    for r in tiles:
        by_slide.setdefault(r["submitter_id"], []).append(r)

    before = len(tiles)
    print(f"[P3-105] {before} tiles over {len(by_slide)} slides -> target {TARGET_TILES_PER_SLIDE}/slide",
          flush=True)

    work = [(sid, rs, thumbs.get(sid, {})) for sid, rs in sorted(by_slide.items())]
    merged: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for rows in ex.map(_densify_slide, work):
            merged.extend(rows)
            done += 1
            if done % 20 == 0:
                print(f"  [P3-105] {done}/{len(work)} slides, {len(merged)} tiles", flush=True)

    # Preserve the original wave explicitly so later analyses can reconstruct the 6-tile sample.
    for r in merged:
        r.setdefault("sampling_wave", "p24-6tile")

    src.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    per = [len([r for r in merged if r["submitter_id"] == s]) for s in by_slide]
    print(f"\n[P3-105] {before} -> {len(merged)} tiles")
    print(f"[P3-105] tiles/slide: min {min(per)}, median {int(np.median(per))}, max {max(per)}")
    print(f"[P3-105] slides at target: {sum(1 for p in per if p >= TARGET_TILES_PER_SLIDE)}/{len(per)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
