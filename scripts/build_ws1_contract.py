"""Stage 3.1A (P3-101): CLI script to verify WSI manifests, generate patient partitions & MPP contract."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_vision.ws1_contract import build_ws1_dataset_and_measurement_contract


def main() -> None:
    c = build_ws1_dataset_and_measurement_contract(seed=42, verify_all_tile_hashes=True)
    m = c["tcga_luad_wsi_manifest"]
    ssr = c["stain_scanner_resolution_audit"]
    mpp = c["pixel_to_micron_calibration"]
    pts = c["patient_partitions_summary"]
    pn = c["independent_pathology_benchmarks"].get("pannuke", {})
    print(f"Contract ID: {c['contract_id']}")
    print(f"  Tiles verified: {m['tiles_verified_on_disk']} / {m['tiles_in_manifest']} (mismatch={m['tiles_hash_or_dim_mismatch']})")
    print(f"  Strategies: {ssr['experimental_strategies']} | Prefixes: {ssr['slide_preparation_prefixes']}")
    print(f"  DeepZoom levels: {ssr['deepzoom_max_level_tile_counts']}")
    print(f"  MPP Status: {mpp['calibration_status']} (with_mpp={mpp['tiles_with_verified_mpp']})")
    print(f"  Patient Partitions (N={pts['n_matched_survival_patients']}): splits={pts['split_counts']}, H1.1_stain={pts['h1_1_stain_partition']}")
    print(f"  PanNuke splits: {list(pn.get('splits', {}).keys())}")


if __name__ == "__main__":
    main()
