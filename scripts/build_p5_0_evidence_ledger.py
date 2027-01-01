"""Build and persist the Phase 5.0 Versioned Evidence Ledger (`artifacts/evidence/evidence_ledger.json`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_intelligence.evidence_engine import build_default_evidence_engine


def main() -> None:
    retriever, ledger = build_default_evidence_engine()
    out_path = ledger.save()
    integrity = ledger.verify_integrity()
    sample = retriever.retrieve("PI3K_AKT_mTOR pathway harmonization KEAP1", top_k=3)
    print(json.dumps({
        "ledger_path": str(out_path),
        "integrity": integrity,
        "sample_query_top3": [r["record"]["record_id"] for r in sample["results"]],
        "sample_related_conflicts": [c["conflict_id"] for c in sample["related_conflicts"]],
    }, indent=2))


if __name__ == "__main__":
    main()
