"""Generate and verify post-commit Phase 5.1/5.2 Final Release Attestation (Findings A, G, H).

Preserves `artifacts/reproducibility/v5_0_artifact_attestation.json` untouched as historical evidence,
writes `artifacts/reproducibility/v5_1_final_release_attestation.json` covering every Phase 5 source,
config, manifest, raw data file, and scientific artifact, reconciles scientific memory counts across
every artifact, and verifies clean-checkout SHA-256 hashes.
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

from athena_intelligence.evidence_engine import VersionedEvidenceLedger
from athena_intelligence.falsification_engine import collect_dependency_fingerprint
from athena_intelligence.scientific_memory import ScientificMemoryStore
from athena_registry import current_git_commit_sha, evaluate_capability_gates, evaluate_workstream_gates

GENERATOR_VERSION = "5.1.0-hardened"
FINAL_ATTESTATION_PATH = ROOT / "artifacts" / "reproducibility" / "v5_1_final_release_attestation.json"

PROTECTED_RELEASE_FILES = [
    # Core manifests & raw data
    "data/manifests/raw_data_manifest.json",
    "data/raw/cbioportal_lung_nci_2022.json",
    # Governance configs
    "configs/hypotheses/P5-H1.1.yaml",
    "configs/capabilities/RESEARCH_ASSISTANT_RESTRICTED.yaml",
    "configs/capabilities/SCIENTIFIC_AUTONOMY_ENABLED.yaml",
    "configs/agents/agent_manifests.yaml",
    "configs/experiments/default_protocol_template.yaml",
    # Phase 5 core source modules & UI
    "packages/athena_contracts/__init__.py",
    "packages/athena_registry/__init__.py",
    "packages/athena_intelligence/evidence_engine.py",
    "packages/athena_intelligence/hypothesis_engine.py",
    "packages/athena_intelligence/experiment_designer.py",
    "packages/athena_intelligence/falsification_engine.py",
    "packages/athena_intelligence/scientific_memory.py",
    "packages/athena_intelligence/research_assistant.py",
    "packages/athena_intelligence/llm_provider.py",
    "packages/athena_orchestration/graph.py",
    "packages/athena_orchestration/agents.py",
    "packages/athena_orchestration/permissions.py",
    "apps/api/athena_api/main.py",
    "apps/web/public/index.html",
    # Persisted scientific & governance artifacts
    "artifacts/evidence/literature_corpus.json",
    "artifacts/evidence/evidence_ledger.json",
    "artifacts/evidence/evidence_faiss.index",
    "artifacts/evidence/evidence_faiss_meta.json",
    "artifacts/evidence/p5_retrieval_benchmark.json",
    "artifacts/hypotheses/p5_sample_hypotheses.json",
    "artifacts/scientific_memory/memory_ledger.json",
    "artifacts/falsification/p5_exit_verification.json",
    "artifacts/p5_h2_1_pi3k_pathway_resolution.json",
    "artifacts/p5_h3_1_pathology_failure_decomposition.json",
    "artifacts/p5_h4_1_second_external_transport_report.json",
    "artifacts/p5_h5_1_causal_and_rl_validity_audit.json",
    "artifacts/reproducibility/v5_0_artifact_attestation.json",
    # Documentation
    "docs/PHASE5_MASTER_BLUEPRINT.md",
    "docs/PHASE5_CLOSEOUT.md",
    "docs/PHASE5_DATA_ACCESS_PROTOCOL.md",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_final_attestation(
    *,
    release_tag: str = "v5.1-phase5-hardened",
    target_commit_sha: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    commit_sha = target_commit_sha or current_git_commit_sha()
    ledger = VersionedEvidenceLedger.load()
    memory = ScientificMemoryStore.load()
    exit_ver = json.loads((ROOT / "artifacts" / "falsification" / "p5_exit_verification.json").read_text(encoding="utf-8"))

    mem_integ = memory.verify_memory_integrity()
    exit_mem_integ = exit_ver.get("scientific_memory_integrity", {})
    memory_counts_reconciled = (
        mem_integ["total_records"] == exit_mem_integ.get("total_records")
        and mem_integ["negative_results_count"] == exit_mem_integ.get("negative_results_count")
        and mem_integ["passed_results_count"] == exit_mem_integ.get("passed_results_count")
        and mem_integ["head_hash"] == exit_mem_integ.get("head_hash")
    )

    attested: dict[str, Any] = {}
    missing: list[str] = []
    for rel in PROTECTED_RELEASE_FILES:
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
        "historical_attestation_preserved": "artifacts/reproducibility/v5_0_artifact_attestation.json",
        "environment_fingerprint": collect_dependency_fingerprint(),
        "verification_scopes": {
            "repository_ci_scope": (
                "Hosted GitHub Actions runs repo-contained governance, registry, capability-gate, "
                "Phase 5 hardening, and API unit tests (excludes gitignored WSI PNGs and PanNuke/MoNuSAC parquets)."
            ),
            "full_scientific_verification_scope": (
                "Local full-data verification executes all dataset-dependent model and statistical tests "
                "against locked raw datasets verified via raw_data_manifest.json."
            ),
        },
        "all_protected_files_present": len(missing) == 0,
        "missing_files": missing,
        "evidence_ledger_integrity": ledger.verify_integrity(),
        "scientific_memory_integrity": mem_integ,
        "scientific_memory_counts_reconciled": memory_counts_reconciled,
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


def verify_attestation(path: Path | None = None) -> dict[str, Any]:
    """Clean-checkout cryptographic verification of every attested file SHA-256 and memory reconciliation."""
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

    ok = (
        len(missing) == 0
        and len(mismatches) == 0
        and bool(data.get("scientific_memory_counts_reconciled"))
        and bool(data.get("evidence_ledger_integrity", {}).get("hash_chain_valid"))
        and bool(data.get("scientific_memory_integrity", {}).get("hash_chain_valid"))
    )
    return {
        "attestation_file": str(target),
        "verified_ok": ok,
        "verified_files_count": verified_count,
        "missing_files": missing,
        "sha256_mismatches": mismatches,
        "scientific_memory_counts_reconciled": data.get("scientific_memory_counts_reconciled"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--tag", default="v5.1-phase5-hardened")
    parser.add_argument("--commit", default=None)
    args = parser.parse_args()
    if args.verify:
        res = verify_attestation()
        print(json.dumps(res, indent=2))
        if not res["verified_ok"]:
            sys.exit(1)
    else:
        payload = generate_final_attestation(release_tag=args.tag, target_commit_sha=args.commit)
        print(json.dumps({k: v for k, v in payload.items() if k != "attested_files"}, indent=2))


if __name__ == "__main__":
    main()
