"""Generate and verify Phase 6 Final Release Attestation (v6.0-phase6-complete).

Preserves `v5_0_artifact_attestation.json` and `v5_1_final_release_attestation.json` untouched
as historical evidence, attests all Phase 6 causal/RL modules, configs, artifacts, UI, and docs,
and verifies clean-checkout SHA-256 integrity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_intelligence.falsification_engine import collect_dependency_fingerprint
from athena_registry import current_git_commit_sha, evaluate_capability_gates, evaluate_workstream_gates

GENERATOR_VERSION = "6.0.0-complete"
FINAL_ATTESTATION_PATH = ROOT / "artifacts" / "reproducibility" / "v6_0_final_release_attestation.json"

PROTECTED_PHASE6_FILES = [
    # Core manifests & historical attestations
    "data/manifests/raw_data_manifest.json",
    "artifacts/reproducibility/v5_0_artifact_attestation.json",
    "artifacts/reproducibility/v5_1_final_release_attestation.json",
    # Phase 6 governance configs
    "configs/hypotheses/P6-H1.1.yaml",
    "configs/capabilities/CAUSAL_ESTIMATION_RESEARCH_READY.yaml",
    "configs/capabilities/CAUSAL_ESTIMATION_VALIDATED.yaml",
    "configs/capabilities/POLICY_EVALUATION_VALIDATED.yaml",
    "configs/capabilities/SCIENTIFIC_AUTONOMY_ENABLED.yaml",
    # Phase 6 causal & RL source modules
    "packages/athena_contracts/__init__.py",
    "packages/athena_causal/estimands.py",
    "packages/athena_causal/target_trial.py",
    "packages/athena_causal/propensity.py",
    "packages/athena_causal/weighting.py",
    "packages/athena_causal/doubly_robust.py",
    "packages/athena_causal/sensitivity.py",
    "packages/athena_causal/marginal_structural.py",
    "packages/athena_causal/diagnostics.py",
    "packages/athena_rl/simulator_audit.py",
    "packages/athena_rl/support.py",
    "packages/athena_rl/offline_evaluation.py",
    "packages/athena_rl/conservative_policy.py",
    "packages/athena_rl/uncertainty.py",
    # API & XSS-safe UI
    "apps/api/athena_api/main.py",
    "apps/web/public/index.html",
    # Persisted Phase 6 artifacts
    "artifacts/p6_h1_1_causal_target_trial_report.json",
    "artifacts/p6_h2_1_longitudinal_msm_report.json",
    "artifacts/p6_h3_1_simulator_audit.json",
    "artifacts/p6_h4_1_ope_evaluation.json",
    # Phase 6 & Phase 7 docs
    "docs/PHASE6_RESEARCH_CHARTER.md",
    "docs/PHASE6_MASTER_BLUEPRINT.md",
    "docs/PHASE6_DATA_ACQUISITION_TRACKER.md",
    "docs/PHASE6_CLOSEOUT.md",
    "docs/PHASE7_RESEARCH_CHARTER.md",
    "docs/PHASE7_MASTER_BLUEPRINT.md",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_v6_attestation(
    *,
    release_tag: str = "v6.0-phase6-complete",
    target_commit_sha: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    commit_sha = target_commit_sha or current_git_commit_sha()
    attested: dict[str, Any] = {}
    missing: list[str] = []
    for rel in PROTECTED_PHASE6_FILES:
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        else:
            attested[rel] = {"sha256": _sha256_file(p), "size_bytes": p.stat().st_size}

    ws_gates = evaluate_workstream_gates()
    cap_gates = evaluate_capability_gates()
    payload = {
        "attestation_schema": "athena-release-attestation-v2",
        "generator_version": GENERATOR_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "release_tag": release_tag,
        "anchored_commit_sha": commit_sha,
        "historical_attestations_preserved": [
            "artifacts/reproducibility/v5_0_artifact_attestation.json",
            "artifacts/reproducibility/v5_1_final_release_attestation.json",
        ],
        "environment_fingerprint": collect_dependency_fingerprint(),
        "verification_scopes": {
            "repository_ci_scope": (
                "Hosted GitHub Actions runs repo-contained governance, capability-gate, Phase 5 hardening, "
                "Phase 6 causal/MSM/simulator/OPE, and API unit suites."
            ),
            "full_scientific_verification_scope": (
                "Local full-data verification additionally runs WSI/PanNuke/MoNuSAC raw-binary suites."
            ),
        },
        "all_protected_files_present": len(missing) == 0,
        "missing_files": missing,
        "global_ws5_unlocked": ws_gates["ws5_unlocked"],
        "active_capabilities": cap_gates["active_capabilities"],
        "locked_capabilities": cap_gates["locked_capabilities"],
        "signing_status": "unsigned_no_gpg_key_configured",
        "attested_files": attested,
    }
    target = output_path or FINAL_ATTESTATION_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def verify_v6_attestation(path: Path | None = None) -> dict[str, Any]:
    target = path or FINAL_ATTESTATION_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []
    verified_count = 0
    for rel, info in data.get("attested_files", {}).items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            continue
        actual = _sha256_file(p)
        if actual != info["sha256"]:
            mismatches.append({"file": rel, "expected": info["sha256"], "actual": actual})
        else:
            verified_count += 1
    return {
        "attestation_file": str(target),
        "verified_ok": len(missing) == 0 and len(mismatches) == 0,
        "verified_files_count": verified_count,
        "missing_files": missing,
        "sha256_mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--tag", default="v6.0-phase6-complete")
    parser.add_argument("--commit", default=None)
    args = parser.parse_args()
    if args.verify:
        res = verify_v6_attestation()
        print(json.dumps(res, indent=2))
        if not res["verified_ok"]:
            sys.exit(1)
    else:
        payload = generate_v6_attestation(release_tag=args.tag, target_commit_sha=args.commit)
        print(json.dumps({k: v for k, v in payload.items() if k != "attested_files"}, indent=2))


if __name__ == "__main__":
    main()
