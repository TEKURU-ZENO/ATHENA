"""Phase 2.4 Data Expansion: Independent MSKCC-LUAD 2020 Cohort + Expanded 6-Tile TCGA-LUAD WSI Set.

1. Fetches `luad_mskcc_2020` (MSKCC J Thorac Oncol 2020, 604 LUAD patients) via cBioPortal REST API
   including patient clinical attributes, sample `PATHOLOGIC_STAGE`, sequenced patient list, and
   driver gene mutations -> `data/raw/cbioportal_mskcc_luad_2020.json`.
2. Expands `wsi_tiles_manifest.json` and `wsi_fullres_tiles_manifest.json` across all survival-matched
   TCGA-LUAD patients present in `gdc_wsi_slide_metadata.json` (~141 matched patients) with up to
   6 full-resolution 512x512 H&E tissue tiles per slide (preserving existing 224 tiles first so
   3-tile vs 6-tile ablations remain strictly comparable).
3. Updates SHA-256 digests in `data/manifests/raw_data_manifest.json`.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
THUMBS = RAW / "wsi_tiles"
FULLRES = RAW / "wsi_fullres_tiles"
MANIFESTS = ROOT / "data" / "manifests"
MANIFEST_PATH = MANIFESTS / "raw_data_manifest.json"
MSKCC_PATH = RAW / "cbioportal_mskcc_luad_2020.json"

ENTREZ_IDS = [7157, 3845, 1956, 6794, 9817, 673, 5290, 4233, 238, 2064, 4763, 5925, 1029, 6597, 472, 5728, 8289, 4780, 8241, 29072]
TILES_PER_SLIDE = 6


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_mskcc_2020() -> dict[str, Any]:
    study = "luad_mskcc_2020"
    base = "https://www.cbioportal.org/api"
    print(f"Fetching cBioPortal study {study}...")
    p_clin = requests.get(f"{base}/studies/{study}/clinical-data?clinicalDataType=PATIENT&pageSize=100000", timeout=60).json()
    s_clin = requests.get(f"{base}/studies/{study}/clinical-data?clinicalDataType=SAMPLE&pageSize=100000", timeout=60).json()
    samples = requests.get(f"{base}/studies/{study}/samples?pageSize=100000", timeout=60).json()
    s2p = {s["sampleId"]: s["patientId"] for s in samples}
    seq_ids = requests.get(f"{base}/sample-lists/{study}_sequenced/sample-ids", timeout=60).json()
    seq_patients = sorted({s2p[s] for s in seq_ids if s in s2p})
    muts = requests.post(
        f"{base}/molecular-profiles/{study}_mutations/mutations/fetch",
        json={"sampleListId": f"{study}_sequenced", "entrezGeneIds": ENTREZ_IDS},
        timeout=90,
    ).json()
    for m in muts:
        if "patientId" not in m and m.get("sampleId") in s2p:
            m["patientId"] = s2p[m["sampleId"]]
    payload = {
        "study_id": study,
        "patient_clinical": p_clin,
        "sample_clinical": s_clin,
        "sequenced_patients": seq_patients,
        "mutations": muts,
    }
    MSKCC_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"  Saved MSKCC 2020: {len(seq_patients)} sequenced patients, {len(p_clin)} patient clin, {len(s_clin)} sample clin, {len(muts)} muts")
    return payload


def _tissue_mask(thumb: Image.Image) -> np.ndarray:
    rgba = np.asarray(thumb.convert("RGBA")).astype(np.float32) / 255.0
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return (sat > 0.08) & (mx < 0.93) & (alpha > 0.5)


def _ensure_thumb(item: tuple[str, str]) -> dict[str, Any] | None:
    sub_id, fid = item
    out_png = THUMBS / f"{sub_id}_{fid[:8]}.png"
    if out_png.exists() and out_png.stat().st_size > 1500:
        return {
            "submitter_id": sub_id,
            "file_id": fid,
            "tile_path": str(out_png.relative_to(ROOT)),
            "sha256": sha256_file(out_png),
            "bytes": out_png.stat().st_size,
            "level": 8,
        }
    for level in (8, 7):
        try:
            r = requests.get(f"https://api.gdc.cancer.gov/tile/{fid}?level={level}&x=0&y=0", timeout=25)
            if r.status_code == 200 and len(r.content) > 1500 and r.headers.get("Content-Type", "").startswith("image"):
                out_png.write_bytes(r.content)
                return {
                    "submitter_id": sub_id,
                    "file_id": fid,
                    "tile_path": str(out_png.relative_to(ROOT)),
                    "sha256": sha256_file(out_png),
                    "bytes": len(r.content),
                    "level": level,
                }
        except Exception:
            continue
    return None


def _fetch_slide_6tiles(args: tuple[dict[str, Any], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    entry, existing_tiles = args
    sub_id, fid, rel = entry["submitter_id"], entry["file_id"], entry["tile_path"].replace("\\", "/")
    thumb_level = int(entry.get("level", 8))

    out = list(existing_tiles)
    have_coords = {(int(r["tile_x"]), int(r["tile_y"])) for r in existing_tiles if "error" not in r}
    if len(out) >= TILES_PER_SLIDE:
        return out[:TILES_PER_SLIDE]

    try:
        meta = requests.get(f"https://api.gdc.cancer.gov/tile/metadata/{fid}", timeout=45).json()
        W, H, ts = int(meta["Width"]), int(meta["Height"]), int(meta["TileSize"])
    except Exception as exc:
        return out if out else [{"submitter_id": sub_id, "file_id": fid, "error": f"metadata: {exc}"}]

    max_level = int(math.ceil(math.log2(max(W, H))))
    scale = 2 ** (max_level - thumb_level)
    mask = _tissue_mask(Image.open(ROOT / rel))
    block = max(1, ts // scale)
    n_tx, n_ty = math.ceil(W / ts), math.ceil(H / ts)

    candidates = []
    for ty in range(n_ty):
        for tx in range(n_tx):
            if (tx, ty) in have_coords:
                continue
            sub = mask[ty * block:(ty + 1) * block, tx * block:(tx + 1) * block]
            if sub.size and sub.mean() >= 0.85:
                candidates.append((tx, ty))

    need = TILES_PER_SLIDE - len(out)
    if candidates and need > 0:
        # Deterministic seed offset distinct from Phase 2's 3-tile RNG so original tiles stay intact
        rng = np.random.default_rng(int(sha256_bytes((fid + ":p24").encode())[:8], 16))
        picks = [candidates[i] for i in rng.choice(len(candidates), size=min(need, len(candidates)), replace=False)]
        for tx, ty in picks:
            path = FULLRES / f"{sub_id}_{fid[:8]}_L{max_level}_{tx}_{ty}.png"
            if not path.exists():
                try:
                    r = requests.get(f"https://api.gdc.cancer.gov/tile/{fid}?level={max_level}&x={tx}&y={ty}", timeout=60)
                    if r.status_code != 200 or not r.headers.get("Content-Type", "").startswith("image"):
                        continue
                    path.write_bytes(r.content)
                except Exception:
                    continue
            b = path.read_bytes()
            out.append({
                "submitter_id": sub_id, "file_id": fid, "slide_width_px": W, "slide_height_px": H,
                "deepzoom_level": max_level, "tile_x": tx, "tile_y": ty, "tile_size": ts,
                "tile_path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_bytes(b),
                "microns_per_pixel": None,
            })
    return out


def expand_wsi_cohort() -> tuple[int, int]:
    THUMBS.mkdir(parents=True, exist_ok=True)
    FULLRES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED / "harmonized_real_oncology_cohort.csv")
    tcga_surv_ids = set(df[df["cohort"] == "TCGA-LUAD"]["submitter_id"])

    old_thumbs = json.loads((MANIFESTS / "wsi_tiles_manifest.json").read_text(encoding="utf-8"))
    thumb_by_sub = {r["submitter_id"]: r for r in old_thumbs}

    slide_meta = json.loads((RAW / "gdc_wsi_slide_metadata.json").read_text(encoding="utf-8")).get("TCGA-LUAD", [])
    to_fetch: list[tuple[str, str]] = []
    seen = set(thumb_by_sub.keys())
    for hit in slide_meta:
        fid = hit.get("file_id")
        sub = ((hit.get("cases") or [{}])[0]).get("submitter_id")
        if fid and sub and sub in tcga_surv_ids and sub not in seen:
            seen.add(sub)
            to_fetch.append((sub, fid))

    print(f"Existing thumb slides: {len(old_thumbs)}; downloading up to {len(to_fetch)} additional TCGA-LUAD survival-matched slides...")
    new_thumbs = []
    if to_fetch:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for res in pool.map(_ensure_thumb, to_fetch):
                if res is not None:
                    new_thumbs.append(res)
    all_thumbs = old_thumbs + new_thumbs
    (MANIFESTS / "wsi_tiles_manifest.json").write_text(json.dumps(all_thumbs, indent=2), encoding="utf-8")

    # Existing fullres tiles keyed by submitter_id (keep order so first 3 stay exact)
    old_full = [r for r in json.loads((MANIFESTS / "wsi_fullres_tiles_manifest.json").read_text(encoding="utf-8")) if "error" not in r]
    existing_by_sub: dict[str, list[dict[str, Any]]] = {}
    for r in old_full:
        existing_by_sub.setdefault(r["submitter_id"], []).append(r)

    tasks = [(t, existing_by_sub.get(t["submitter_id"], [])) for t in all_thumbs]
    expanded_full: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_fetch_slide_6tiles, tasks):
            expanded_full.extend(res)

    ok_tiles = [r for r in expanded_full if "error" not in r]
    (MANIFESTS / "wsi_fullres_tiles_manifest.json").write_text(json.dumps(expanded_full, indent=2), encoding="utf-8")
    print(f"WSI expanded: {len(all_thumbs)} thumbnail slides, {len(ok_tiles)} full-res 512px tiles.")
    return len(all_thumbs), len(ok_tiles)


def main() -> None:
    msk = fetch_mskcc_2020()
    n_thumbs, n_full = expand_wsi_cohort()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Update hashes for modified manifests and add MSKCC 2020
    by_name = {s["name"]: s for s in manifest["external_sources"]}
    by_name["NCI_GDC_REAL_WSI_TILES_PNG"].update({
        "sha256": sha256_file(MANIFESTS / "wsi_tiles_manifest.json"),
        "record_count": n_thumbs,
    })
    by_name["NCI_GDC_REAL_WSI_FULLRES_TILES_PNG"].update({
        "file": "data/manifests/wsi_fullres_tiles_manifest.json",
        "sha256": sha256_file(MANIFESTS / "wsi_fullres_tiles_manifest.json"),
        "record_count": n_full,
    })
    by_name["CBIOPORTAL_MSKCC_LUAD_2020"] = {
        "name": "CBIOPORTAL_MSKCC_LUAD_2020",
        "endpoint": "https://www.cbioportal.org/api/studies/luad_mskcc_2020",
        "file": "data/raw/cbioportal_mskcc_luad_2020.json",
        "sha256": sha256_file(MSKCC_PATH),
        "record_count": len(msk["sequenced_patients"]),
    }
    manifest["external_sources"] = list(by_name.values())
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
