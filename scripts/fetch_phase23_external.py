"""Fetch Phase 2.3 external validation datasets (MoNuSeg 2018 train split + OncoSG LUAD 2020).

1. `RationAI/MoNuSeg` train split (`30` expert-annotated H&E slides) for training a learned PyTorch U-Net
   nuclei segmentation baseline (saved to git-ignored `data/raw/monuseg_train.parquet`).
2. `luad_oncosg_2020` (OncoSG Nature Genetics 2020, 305 LUAD patients) via cBioPortal REST API
   as a genuinely independent external survival + genomics validation cohort.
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
MONUSEG_TRAIN_URL = (
    "https://huggingface.co/datasets/RationAI/MoNuSeg/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
MONUSEG_TRAIN_PATH = RAW / "monuseg_train.parquet"
ONCOSG_PATH = RAW / "cbioportal_oncosg_luad_2020.json"

ENTREZ_IDS = [7157, 3845, 1956, 6794, 9817, 673, 5290, 4233, 238, 2064, 4763, 5925, 1029, 6597, 472, 5728, 8289, 4780, 8241, 29072]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_oncosg() -> dict:
    study = "luad_oncosg_2020"
    base = "https://www.cbioportal.org/api"
    print(f"Fetching cBioPortal study {study}...")
    clin = requests.get(f"{base}/studies/{study}/clinical-data?clinicalDataType=PATIENT&pageSize=100000", timeout=60).json()
    samples = requests.get(f"{base}/studies/{study}/samples?pageSize=100000", timeout=60).json()
    s2p = {s["sampleId"]: s["patientId"] for s in samples}
    seq_ids = requests.get(f"{base}/sample-lists/{study}_sequenced/sample-ids", timeout=60).json()
    seq_patients = sorted({s2p[s] for s in seq_ids if s in s2p})
    muts = requests.post(
        f"{base}/molecular-profiles/{study}_mutations/mutations/fetch",
        json={"sampleListId": f"{study}_sequenced", "entrezGeneIds": ENTREZ_IDS},
        timeout=90,
    ).json()
    # Normalize patientId on mutations
    for m in muts:
        if "patientId" not in m and m.get("sampleId") in s2p:
            m["patientId"] = s2p[m["sampleId"]]
    payload = {
        "study_id": study,
        "clinical": clin,
        "sequenced_patients": seq_patients,
        "mutations": muts,
    }
    ONCOSG_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"  Saved OncoSG: {len(seq_patients)} sequenced patients, {len(clin)} clin records, {len(muts)} driver mutations")
    return payload


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if not MONUSEG_TRAIN_PATH.exists():
        print(f"Downloading MoNuSeg train parquet -> {MONUSEG_TRAIN_PATH} ...")
        r = requests.get(MONUSEG_TRAIN_URL, timeout=240, stream=True)
        r.raise_for_status()
        with MONUSEG_TRAIN_PATH.open("wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    train_sha = sha256_file(MONUSEG_TRAIN_PATH)
    n_train = pq.read_table(MONUSEG_TRAIN_PATH, columns=["patient"]).num_rows
    print(f"MoNuSeg train parquet ready: {n_train} slides, sha256={train_sha}")

    oncosg = fetch_oncosg()
    oncosg_sha = sha256_file(ONCOSG_PATH)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    keep_names = {s["name"] for s in manifest["external_sources"]} - {"MONUSEG_2018_TRAIN_PARQUET", "CBIOPORTAL_ONCOSG_LUAD_2020"}
    sources = [s for s in manifest["external_sources"] if s["name"] in keep_names]
    sources.extend([
        {
            "name": "MONUSEG_2018_TRAIN_PARQUET",
            "endpoint": MONUSEG_TRAIN_URL,
            "file": "data/raw/monuseg_train.parquet",
            "sha256": train_sha,
            "record_count": n_train,
        },
        {
            "name": "CBIOPORTAL_ONCOSG_LUAD_2020",
            "endpoint": "https://www.cbioportal.org/api/studies/luad_oncosg_2020",
            "file": "data/raw/cbioportal_oncosg_luad_2020.json",
            "sha256": oncosg_sha,
            "record_count": len(oncosg["sequenced_patients"]),
        },
    ])
    manifest["external_sources"] = sources
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
