"""Fetch and SHA-256 lock RationAI/MoNuSAC untouched external pathology benchmark (P4-102 / P4.1D)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ARTIFACTS = ROOT / "artifacts"
MANIFEST_PATH = ROOT / "data" / "manifests" / "raw_data_manifest.json"

URLS = {
    "test": "https://huggingface.co/api/datasets/RationAI/MoNuSAC/parquet/default/test/0.parquet",
    "train": "https://huggingface.co/api/datasets/RationAI/MoNuSAC/parquet/default/train/0.parquet",
}
TISSUE_NAMES = {0: "Breast", 1: "Kidney", 2: "Lung", 3: "Prostate"}
CAT_NAMES = {0: "Ambiguous", 1: "Epithelial", 2: "Lymphocyte", 3: "Macrophage", 4: "Neutrophil"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)


def summarize_split(path: Path) -> dict[str, Any]:
    df = pd.read_parquet(path, columns=["patient", "tissue", "categories"])
    patients = sorted({str(p) for p in df["patient"].tolist()})
    tissue_counts: dict[str, int] = {}
    for t in df["tissue"].tolist():
        name = TISSUE_NAMES.get(int(t), str(t))
        tissue_counts[name] = tissue_counts.get(name, 0) + 1
    cat_counts: dict[str, int] = {v: 0 for v in CAT_NAMES.values()}
    total_inst = 0
    for cats in df["categories"].tolist():
        for c in cats:
            cname = CAT_NAMES.get(int(c), str(c))
            cat_counts[cname] = cat_counts.get(cname, 0) + 1
            total_inst += 1
    return {
        "file": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256_file(path),
        "n_images": int(len(df)),
        "n_patients": len(patients),
        "patients": patients,
        "tissue_counts": tissue_counts,
        "n_lung_images": int(tissue_counts.get("Lung", 0)),
        "total_gt_nuclei": int(total_inst),
        "class_instance_counts": cat_counts,
    }


def _register_manifest_entry(name: str, endpoint: str, rel_file: str, sha: str, count: int, note: str) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sources = [s for s in manifest.get("external_sources", []) if s.get("name") != name]
    sources.append({
        "name": name,
        "endpoint": endpoint,
        "file": rel_file,
        "sha256": sha,
        "record_count": count,
        "provenance_note": note,
    })
    manifest["external_sources"] = sources
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    test_path = RAW / "monusac_test.parquet"
    train_path = RAW / "monusac_train.parquet"
    download(URLS["test"], test_path)
    download(URLS["train"], train_path)

    test_summary = summarize_split(test_path)
    train_summary = summarize_split(train_path)
    overlap = sorted(set(test_summary["patients"]) & set(train_summary["patients"]))

    # Check zero patient overlap against TCGA-LUAD survival cohort
    tcga_csv = ROOT / "data" / "processed" / "harmonized_real_oncology_cohort.csv"
    tcga_subs = set(pd.read_csv(tcga_csv)["submitter_id"].astype(str).tolist()) if tcga_csv.exists() else set()
    test_tcga_overlap = sorted({p[:12] for p in test_summary["patients"]} & tcga_subs)

    manifest_doc = {
        "benchmark_id": "STAGE-4.1D-P4-102-MONUSAC-BENCHMARK",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "RationAI/MoNuSAC",
        "license": "CC-BY-NC-SA-4.0",
        "source_paper": "Verma et al., MoNuSAC2020: A Multi-Organ Nuclei Segmentation and Classification Challenge, IEEE TMI 2021",
        "survival_linkage": "NONE_PROHIBITED (independent pathology phenotyping benchmark only)",
        "patient_overlap_train_vs_test": overlap,
        "patient_disjoint_train_test": len(overlap) == 0,
        "test_overlap_tcga_luad_survival_patients": test_tcga_overlap,
        "splits": {
            "train": {"role": "BENCHMARK_TRAIN", **{k: v for k, v in train_summary.items() if k != "patients"}},
            "test": {"role": "UNTOUCHED_EXTERNAL_HOLDOUT", **{k: v for k, v in test_summary.items() if k != "patients"}},
        },
    }
    (ARTIFACTS / "monusac_benchmark_manifest.json").write_text(
        json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8"
    )
    _register_manifest_entry(
        name="MONUSAC_2020_TEST_PARQUET",
        endpoint=URLS["test"],
        rel_file="data/raw/monusac_test.parquet",
        sha=test_summary["sha256"],
        count=test_summary["n_images"],
        note="Phase 4.1D untouched external multi-class nuclei benchmark (test split, locked before training).",
    )
    _register_manifest_entry(
        name="MONUSAC_2020_TRAIN_PARQUET",
        endpoint=URLS["train"],
        rel_file="data/raw/monusac_train.parquet",
        sha=train_summary["sha256"],
        count=train_summary["n_images"],
        note="Phase 4.1D MoNuSAC train split.",
    )
    print(json.dumps({
        "test_sha256": test_summary["sha256"],
        "test_n_images": test_summary["n_images"],
        "test_n_patients": test_summary["n_patients"],
        "test_n_lung": test_summary["n_lung_images"],
        "test_gt_nuclei": test_summary["total_gt_nuclei"],
        "train_n_images": train_summary["n_images"],
        "patient_disjoint_train_test": len(overlap) == 0,
        "tcga_overlap_count": len(test_tcga_overlap),
    }, indent=2))


if __name__ == "__main__":
    main()
