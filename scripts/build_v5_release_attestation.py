"""Generate cryptographic v5.0 artifact attestation receipt across all Phase 5 deliverables."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_intelligence.evidence_engine import build_default_evidence_engine
from athena_intelligence.scientific_memory import ScientificMemoryStore
from athena_registry import current_git_commit_sha, evaluate_capability_gates, evaluate_workstream_gates


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ATTESTED_FILES = [
    "data/manifests/raw_data_manifest.json",
    "configs/hypotheses/P5-H1.1.yaml",
    "configs/capabilities/RESEARCH_ASSISTANT_RESTRICTED.yaml",
    "configs/capabilities/SCIENTIFIC_AUTONOMY_ENABLED.yaml",
    "configs/agents/agent_manifests.yaml",
    "configs/experiments/default_protocol_template.yaml",
    "artifacts/evidence/literature_corpus.json",
    "artifacts/evidence/evidence_ledger.json",
    "artifacts/evidence/evidence_faiss_meta.json",
    "artifacts/hypotheses/p5_sample_hypotheses.json",
    "artifacts/scientific_memory/memory_ledger.json",
    "artifacts/falsification/p5_exit_verification.json",
    "artifacts/p5_h2_1_pi3k_pathway_resolution.json",
    "artifacts/p5_h3_1_pathology_failure_decomposition.json",
    "artifacts/p5_h4_1_second_external_transport_report.json",
    "artifacts/p5_h5_1_causal_and_rl_validity_audit.json",
    "docs/PHASE5_MASTER_BLUEPRINT.md",
    "docs/PHASE5_CLOSEOUT.md",
    "docs/PHASE5_DATA_ACCESS_PROTOCOL.md",
]


def main() -> None:
    # Refresh evidence ledger + FAISS index so newly generated P5 audit artifacts are indexed & verified
    retriever, ledger = build_default_evidence_engine()
    ledger.save()
    vec_meta = retriever.save_vector_index()
    mem = ScientificMemoryStore.load()

    file_hashes: dict[str, Any] = {}
    missing: list[str] = []
    for rel in ATTESTED_FILES:
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        else:
            file_hashes[rel] = {
                "sha256": _sha256_file(p),
                "size_bytes": p.stat().st_size,
            }

    out_dir = ROOT / "artifacts" / "reproducibility"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v5_0_artifact_attestation.json"

    ws_gates = evaluate_workstream_gates()
    cap_gates = evaluate_capability_gates()
    payload = {
        "release_tag_target": "v5.0-phase5-closeout",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit_sha": current_git_commit_sha(),
        "all_attested_files_present": len(missing) == 0,
        "missing_files": missing,
        "evidence_ledger_integrity": ledger.verify_integrity(),
        "scientific_memory_integrity": mem.verify_memory_integrity(),
        "vector_index_backend": vec_meta.get("vector_index_backend"),
        "faiss_index_sha256": vec_meta.get("faiss_index_sha256"),
        "global_ws5_unlocked": ws_gates["ws5_unlocked"],
        "active_capabilities": cap_gates["active_capabilities"],
        "locked_capabilities": cap_gates["locked_capabilities"],
        "attested_files": file_hashes,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "attested_files"}, indent=2))


if __name__ == "__main__":
    main()
