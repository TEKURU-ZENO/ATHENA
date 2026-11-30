"""Phase 2 supplementary fetch (ATHENA-101 / ATHENA-102).

1. Full-resolution H&E tiles: for every TCGA-LUAD slide whose low-resolution thumbnail was downloaded,
   query the GDC Deep Zoom metadata (Width/Height/TileSize), locate tissue in the thumbnail
   (HSV saturation threshold), and download up to N full-resolution 512 px tiles from tissue regions.
   These are the only inputs to nuclei segmentation; thumbnails are used solely for tissue localisation.
2. cBioPortal profiled-sample lists: which patients were actually sequenced, so that "no mutation record"
   can be distinguished from "not profiled" (wild-type vs. missing).

No values are imputed or generated here. Microns-per-pixel is NOT exposed by the GDC tile API, so all
morphology downstream is reported in pixels at the slide's native (maximum) Deep Zoom level.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
THUMBS = RAW / "wsi_tiles"
FULLRES = RAW / "wsi_fullres_tiles"
MANIFESTS = ROOT / "data" / "manifests"
TILES_PER_SLIDE = 3


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tissue_mask(thumb: Image.Image) -> np.ndarray:
    rgba = np.asarray(thumb.convert("RGBA")).astype(np.float32) / 255.0
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return (sat > 0.08) & (mx < 0.93) & (alpha > 0.5)


def fetch_slide(entry: dict) -> list[dict]:
    sub_id, fid, rel = entry["submitter_id"], entry["file_id"], entry["tile_path"]
    thumb_level = int(entry.get("level", 8))
    try:
        meta = requests.get(f"https://api.gdc.cancer.gov/tile/metadata/{fid}", timeout=60).json()
        W, H, ts = int(meta["Width"]), int(meta["Height"]), int(meta["TileSize"])
    except Exception as exc:
        return [{"submitter_id": sub_id, "file_id": fid, "error": f"metadata: {exc}"}]
    max_level = int(math.ceil(math.log2(max(W, H))))
    scale = 2 ** (max_level - thumb_level)  # full-res pixels per thumbnail pixel
    mask = tissue_mask(Image.open(ROOT / rel))
    block = max(1, ts // scale)  # thumbnail pixels per full-res tile
    n_tx, n_ty = math.ceil(W / ts), math.ceil(H / ts)
    candidates = []
    for ty in range(n_ty):
        for tx in range(n_tx):
            sub = mask[ty * block:(ty + 1) * block, tx * block:(tx + 1) * block]
            if sub.size and sub.mean() >= 0.85:
                candidates.append((tx, ty))
    if not candidates:
        return [{"submitter_id": sub_id, "file_id": fid, "error": "no tissue tile >=85% coverage"}]
    rng = np.random.default_rng(int(sha256_bytes(fid.encode())[:8], 16))
    picks = [candidates[i] for i in rng.choice(len(candidates), size=min(TILES_PER_SLIDE, len(candidates)), replace=False)]
    out = []
    for tx, ty in picks:
        path = FULLRES / f"{sub_id}_{fid[:8]}_L{max_level}_{tx}_{ty}.png"
        if not path.exists():
            try:
                r = requests.get(f"https://api.gdc.cancer.gov/tile/{fid}?level={max_level}&x={tx}&y={ty}", timeout=90)
                if r.status_code != 200 or not r.headers.get("Content-Type", "").startswith("image"):
                    out.append({"submitter_id": sub_id, "file_id": fid, "error": f"tile http {r.status_code}"})
                    continue
                path.write_bytes(r.content)
            except Exception as exc:
                out.append({"submitter_id": sub_id, "file_id": fid, "error": f"tile: {exc}"})
                continue
        b = path.read_bytes()
        out.append({
            "submitter_id": sub_id, "file_id": fid, "slide_width_px": W, "slide_height_px": H,
            "deepzoom_level": max_level, "tile_x": tx, "tile_y": ty, "tile_size": ts,
            "tile_path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_bytes(b),
            "microns_per_pixel": None,
        })
    return out


def fetch_profiled_samples() -> dict:
    out = {}
    for study in ["luad_tcga_pan_can_atlas_2018", "luad_cptac_gdc"]:
        seq = requests.get(f"https://www.cbioportal.org/api/sample-lists/{study}_sequenced/sample-ids", timeout=120).json()
        samples = requests.get(f"https://www.cbioportal.org/api/studies/{study}/samples", timeout=120).json()
        s2p = {s["sampleId"]: s["patientId"] for s in samples}
        out[study] = sorted({s2p[s] for s in seq if s in s2p})
        print(f"  {study}: {len(out[study])} sequenced patients")
    return out


def main() -> None:
    FULLRES.mkdir(parents=True, exist_ok=True)
    print("1. cBioPortal profiled (sequenced) patients...")
    prof = fetch_profiled_samples()
    (RAW / "cbioportal_profiled_patients.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")

    print("2. Full-resolution H&E tiles from tissue regions...")
    thumbs = json.loads((MANIFESTS / "wsi_tiles_manifest.json").read_text(encoding="utf-8"))
    records: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(fetch_slide, thumbs):
            records.extend(res)
            ok = sum(1 for r in records if "error" not in r)
            print(f"  tiles ok so far: {ok}", flush=True)
    (MANIFESTS / "wsi_fullres_tiles_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("done:", sum(1 for r in records if "error" not in r), "tiles;", sum(1 for r in records if "error" in r), "errors")


if __name__ == "__main__":
    main()
