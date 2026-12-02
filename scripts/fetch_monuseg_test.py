"""Fetch public MoNuSeg test split (RationAI/MoNuSeg on Hugging Face) for nuclei segmentation validation.

No synthetic data: downloads expert-annotated H&E pathology patches and instance masks
(MoNuSeg 2018 test benchmark, 14 multi-organ H&E images at 40x) and records the SHA-256 hash
in `data/manifests/raw_data_manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "manifests" / "raw_data_manifest.json"
MONUSEG_URL = (
    "https://huggingface.co/datasets/RationAI/MoNuSeg/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
)
MONUSEG_PATH = RAW / "monuseg_test.parquet"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if not MONUSEG_PATH.exists():
        print(f"Downloading MoNuSeg test parquet -> {MONUSEG_PATH} ...")
        r = requests.get(MONUSEG_URL, timeout=180, stream=True)
        r.raise_for_status()
        with MONUSEG_PATH.open("wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    digest = sha256_file(MONUSEG_PATH)
    tbl = pq.read_table(MONUSEG_PATH, columns=["patient", "tissue"])
    n_rows = tbl.num_rows
    print(f"Loaded MoNuSeg test parquet: {n_rows} images, sha256={digest}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sources = [s for s in manifest["external_sources"] if s["name"] != "MONUSEG_2018_TEST_PARQUET"]
    sources.append({
        "name": "MONUSEG_2018_TEST_PARQUET",
        "endpoint": MONUSEG_URL,
        "file": "data/raw/monuseg_test.parquet",
        "sha256": digest,
        "record_count": n_rows,
    })
    manifest["external_sources"] = sources
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
