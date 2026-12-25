"""Run H2.2: three-level structural, practical and posterior mechanistic identifiability.

Writes artifacts/h2_2_identifiability.json BEFORE printing anything, because the analysis costs
roughly 40 minutes of ODE solves and an earlier run was lost to a formatting error in its own
summary print. Results are persisted first, then reported.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from athena_longitudinal.identifiability import (  # noqa: E402
    PARAM_NAMES,
    run_h2_2_identifiability,
)
from athena_registry import prepare_registered_run, save_run_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
HYPOTHESIS_ID = "H2.2"
STAGE = "3.2-P3-106B"


def _plain(obj):
    """Recursively convert pydantic models, dataclasses and containers to plain JSON types.

    IdentifiabilityReport is a PYDANTIC model, not a dataclass, so a dataclass-only converter
    leaves it untouched and json.dumps then raises on it -- which would discard roughly 40 minutes
    of ODE solves at the very last step. Both kinds are handled, pydantic first.
    """
    if hasattr(obj, "model_dump"):
        return _plain(obj.model_dump())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _plain(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def main() -> dict:
    _spec, manifest = prepare_registered_run(
        HYPOTHESIS_ID,
        notes=STAGE,
        provenance_origins=["PRIOR_HEURISTIC", "INFERRED_MECHANISTIC", "SIMULATED_MECHANISTIC"],
        tuning_datasets=["GDC-LONGITUDINAL-AUDIT"],
        evaluation_datasets=["GDC-LONGITUDINAL-AUDIT"],
        verify_hashes=False,
    )

    t0 = time.time()
    res = run_h2_2_identifiability()
    elapsed = time.time() - t0

    report = _plain(res.report)
    # The real field names on IdentifiabilityReport; a check against invented names would pass
    # vacuously and report a partition as present when it was not.
    partitions_present = all(
        report.get(k) is not None for k in (
            "structural_identifiability", "practical_identifiability", "posterior_uncertainty",
        )
    )

    gate = {
        "unidentifiable_point_estimate_violations": int(res.violations),
        "criterion_met": bool(res.violations == 0),
        "all_three_partitions_present": bool(partitions_present),
        "partition_keys_found": sorted(k for k in report if k != "origin"),
        "n_parameters": len(PARAM_NAMES),
        "n_emitted_as_point_estimates": sum(
            1 for d in res.decisions.values() if d.get("reported_as") == "POINT_ESTIMATE"
        ),
    }
    verdict = "PASSED" if (gate["criterion_met"] and gate["all_three_partitions_present"]) \
        else "FAILED"

    out = {
        "stage": STAGE,
        "hypothesis_id": HYPOTHESIS_ID,
        "run_id": manifest.run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "identifiability_report": report,
        "per_parameter_decisions": _plain(res.decisions),
        "summary": _plain(res.summary),
        "h2_2_acceptance_gate": gate,
        "verdict": verdict,
        "claim_scope": (
            "This bounds what a mechanistic WS2 study could recover on a realistic clinical "
            "surveillance schedule. It is a property of the schedule and the model, not of any "
            "patient, and no parameter value here is presented as a recovered biological quantity."
        ),
    }
    # Persist BEFORE printing.
    (ARTIFACTS / "h2_2_identifiability.json").write_text(json.dumps(out, indent=2, default=float))

    save_run_manifest(
        manifest,
        metrics={"unidentifiable_point_estimate_violations": float(res.violations)},
        status="COMPLETED", output_dir=ARTIFACTS / "run_manifests",
    )

    print(f"[H2.2] elapsed {elapsed:.0f}s  verdict {verdict}")
    print(json.dumps(gate, indent=2, default=float))
    for n in PARAM_NAMES:
        d = res.decisions.get(n, {})
        print(f"  {n:12s} -> {d.get('reported_as')}")
    return out


if __name__ == "__main__":
    main()
