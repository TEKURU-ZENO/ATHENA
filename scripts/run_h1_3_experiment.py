"""Run H1.3 stages: freeze the configuration, read the locked fold3 test once, assess reliability.

Usage:
    python scripts/run_h1_3_experiment.py freeze
    python scripts/run_h1_3_experiment.py test
    python scripts/run_h1_3_experiment.py stability
    python scripts/run_h1_3_experiment.py gate

Training is launched separately (athena_vision.h1_3_experiment.train_h1_3) because it is long
running. `test` reads PanNuke fold3 and refuses to run twice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from athena_registry import prepare_registered_run, save_run_manifest  # noqa: E402
from athena_vision.h1_3_experiment import (  # noqa: E402
    HYPOTHESIS_ID,
    REGISTERED_CROSS_STAIN_THRESHOLD,
    REGISTERED_ICC_THRESHOLD,
    REGISTERED_MPQ_THRESHOLD,
    STAGE,
    freeze_h1_3_config,
    run_h1_3_locked_test,
)
from athena_vision.h1_3_stability import run_h1_3_stability  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def _gate() -> dict:
    """Combine the three registered criteria into one verdict. Reads existing artifacts only."""
    tp = ARTIFACTS / "h1_3_report.json"
    sp = ARTIFACTS / "h1_3_stability.json"
    if not tp.exists():
        raise FileNotFoundError("run the locked fold3 test first")
    test = json.loads(tp.read_text())
    mpq = float(test["h1_3_phenotype_gate"]["primary_value"])

    icc = stain = None
    if sp.exists():
        st = json.loads(sp.read_text())
        icc = st["h1_3_reliability_gate"]["slide_mean_contact_icc_k"]
        stain = st["h1_3_reliability_gate"]["cross_stain_contact_pearson_r"]

    c1 = bool(mpq >= REGISTERED_MPQ_THRESHOLD)
    c2 = bool(icc is not None and icc >= REGISTERED_ICC_THRESHOLD)
    c3 = bool(stain is not None and stain >= REGISTERED_CROSS_STAIN_THRESHOLD)

    gate = {
        "c1_multiclass_phenotype_pq": {"value": mpq, "threshold": REGISTERED_MPQ_THRESHOLD,
                                       "pass": c1},
        "c2_slide_mean_contact_icc_k": {"value": icc, "threshold": REGISTERED_ICC_THRESHOLD,
                                        "pass": c2},
        "c3_cross_stain_contact_pearson_r": {"value": stain,
                                             "threshold": REGISTERED_CROSS_STAIN_THRESHOLD,
                                             "pass": c3},
        "verdict": "PASSED" if (c1 and c2 and c3) else "FAILED",
    }
    (ARTIFACTS / "h1_3_gate.json").write_text(json.dumps(gate, indent=2, default=float))
    print(json.dumps(gate, indent=2, default=float))
    return gate


def main(stage: str) -> None:
    if stage == "freeze":
        print(json.dumps(freeze_h1_3_config(), indent=2, default=float)[:1200])
    elif stage == "test":
        _spec, manifest = prepare_registered_run(
            HYPOTHESIS_ID, notes=STAGE,
            provenance_origins=["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
            tuning_datasets=["PANNUKE-FOLD2"],
            evaluation_datasets=["PANNUKE-FOLD3"],
            verify_hashes=False,
        )
        rep = run_h1_3_locked_test()
        g = rep["h1_3_phenotype_gate"]
        save_run_manifest(manifest, metrics={"multiclass_phenotype_pq": float(g["primary_value"])},
                          status="COMPLETED", output_dir=ARTIFACTS / "run_manifests")
        print(json.dumps(g, indent=2, default=float))
    elif stage == "stability":
        rep = run_h1_3_stability()
        print(json.dumps(rep["h1_3_reliability_gate"], indent=2, default=float))
        print(json.dumps(rep["reliability"], indent=2, default=float))
    elif stage == "gate":
        _gate()
    else:
        raise SystemExit(f"unknown stage: {stage}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gate")
