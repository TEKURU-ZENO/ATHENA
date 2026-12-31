"""Run Phase 4.3 (WS-MOL): P4-H3.1 multi-assay molecular & knowledge graph validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_omics.p4_molecular import run_p4_h3_1_molecular_validation
from athena_registry import prepare_registered_run, save_run_manifest

ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    _, manifest = prepare_registered_run(
        "P4-H3.1",
        seed=4301,
        tuning_datasets=["TCGA-LUAD-CPTAC-MULTIASSAY"],
        evaluation_datasets=["TCGA-LUAD-CPTAC-MULTIASSAY"],
        verify_hashes=False,
        model_version="p4-ws-mol-v1",
        parameter_version="64gene-8pathway-oof-eb",
    )
    report = run_p4_h3_1_molecular_validation()
    report["run_id"] = manifest.run_id
    out = ARTIFACTS / "p4_h3_1_molecular_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_run_manifest(manifest, metrics=report["acceptance_gate"], status=report["verdict"])
    print(json.dumps({
        "verdict": report["verdict"],
        "n_rna": report["n_patients_with_rna"],
        "n_cnv": report["n_patients_with_cnv"],
        "batch_harmonization_oof": report["batch_harmonization_oof"],
        "acceptance_gate": report["acceptance_gate"],
    }, indent=2))


if __name__ == "__main__":
    main()
