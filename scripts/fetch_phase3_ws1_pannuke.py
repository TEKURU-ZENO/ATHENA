"""Fetch public PanNuke 5-class pathology benchmark (RationAI/PanNuke on Hugging Face).

License: CC-BY-NC-SA-4.0 (https://huggingface.co/datasets/RationAI/PanNuke).
Strict governance boundary: used EXCLUSIVELY as a multi-class nuclear segmentation & cell phenotyping
benchmark (Neoplastic, Inflammatory, Connective, Dead, Epithelial). Never joined or treated as a LUAD
survival cohort.
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "manifests" / "raw_data_manifest.json"
ARTIFACTS_DIR = ROOT / "artifacts"

PANNUKE_CLASS_NAMES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
PANNUKE_SPLITS: dict[str, dict[str, str]] = {
    "fold1": {
        "source_name": "PANNUKE_FOLD1_PARQUET",
        "file": "data/raw/pannuke_fold1.parquet",
        "url": "https://huggingface.co/api/datasets/RationAI/PanNuke/parquet/default/fold1/0.parquet",
        "role": "BENCHMARK_TRAIN",
    },
    "fold2": {
        "source_name": "PANNUKE_FOLD2_PARQUET",
        "file": "data/raw/pannuke_fold2.parquet",
        "url": "https://huggingface.co/api/datasets/RationAI/PanNuke/parquet/default/fold2/0.parquet",
        "role": "BENCHMARK_TRAIN",
    },
    "fold3": {
        "source_name": "PANNUKE_FOLD3_PARQUET",
        "file": "data/raw/pannuke_fold3.parquet",
        "url": "https://huggingface.co/api/datasets/RationAI/PanNuke/parquet/default/fold3/0.parquet",
        "role": "BENCHMARK_TEST",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sources_by_name = {s["name"]: s for s in manifest["external_sources"]}

    summary: dict[str, Any] = {
        "dataset": "RationAI/PanNuke",
        "license": "CC-BY-NC-SA-4.0",
        "source_paper": "Gamper et al., PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and Classification",
        "classes": PANNUKE_CLASS_NAMES,
        "survival_linkage": "NONE_PROHIBITED (pathology phenotyping benchmark only; never merged into LUAD survival cohort)",
        "splits": {},
    }

    for split_name, cfg in PANNUKE_SPLITS.items():
        out_path = ROOT / cfg["file"]
        if not out_path.exists():
            print(f"Downloading PanNuke {split_name} -> {out_path} ...")
            r = requests.get(cfg["url"], timeout=300, stream=True, allow_redirects=True)
            r.raise_for_status()
            tmp_path = out_path.with_suffix(".parquet.part")
            with tmp_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            tmp_path.replace(out_path)
        else:
            print(f"Found existing {out_path}")

        digest = sha256_file(out_path)
        pf = pq.ParquetFile(out_path)
        tbl = pf.read(columns=["categories", "tissue"])
        n_rows = tbl.num_rows
        cat_field = tbl.schema.field("categories").type
        tissue_field = tbl.schema.field("tissue").type

        class_counts: collections.Counter[int] = collections.Counter()
        for row_cats in tbl["categories"].to_pylist():
            for c in row_cats:
                class_counts[int(c)] += 1

        tissue_counts: collections.Counter[int] = collections.Counter(
            int(t) for t in tbl["tissue"].to_pylist()
        )
        # Check pyarrow metadata if ClassLabel names are stored in pandas/hf schema
        hf_meta = tbl.schema.metadata or {}
        summary["splits"][split_name] = {
            "role": cfg["role"],
            "file": cfg["file"],
            "sha256": digest,
            "n_patches": n_rows,
            "total_gt_nuclei": int(sum(class_counts.values())),
            "class_instance_counts": {
                PANNUKE_CLASS_NAMES[i]: int(class_counts[i]) for i in range(len(PANNUKE_CLASS_NAMES))
            },
            "n_distinct_tissues": len(tissue_counts),
            "lung_tissue_index_10_patches": int(tissue_counts.get(10, 0)),
        }
        print(f"  {split_name}: patches={n_rows}, nuclei={sum(class_counts.values())}, classes={summary['splits'][split_name]['class_instance_counts']}, sha256={digest[:12]}...")

        sources_by_name[cfg["source_name"]] = {
            "name": cfg["source_name"],
            "endpoint": cfg["url"],
            "file": cfg["file"],
            "sha256": digest,
            "record_count": n_rows,
        }

    # Reassemble preserving original order + deterministic new keys
    ordered_names = [s["name"] for s in manifest["external_sources"] if s["name"] not in PANNUKE_SPLITS]
    new_sources = []
    seen = set()
    for s in manifest["external_sources"]:
        n = s["name"]
        if n not in seen:
            new_sources.append(sources_by_name[n])
            seen.add(n)
    for cfg in PANNUKE_SPLITS.values():
        n = cfg["source_name"]
        if n not in seen:
            new_sources.append(sources_by_name[n])
            seen.add(n)
    manifest["external_sources"] = new_sources
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary_path = ARTIFACTS_DIR / "pannuke_benchmark_manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {MANIFEST_PATH} and wrote {summary_path}")


if __name__ == "__main__":
    main()
