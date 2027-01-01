"""Fetch and upstream-reconcile peer-reviewed landmark literature via Europe PMC (P5-005, Finding B)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_contracts import LiteratureVerificationTier
from athena_intelligence.evidence_engine import (
    EVIDENCE_DIR,
    build_default_evidence_engine,
    fetch_europepmc_literature,
    reconcile_literature_metadata,
    verify_claim_support_span,
)

LANDMARK_QUERIES = [
    ("Comprehensive molecular profiling of lung adenocarcinoma TCGA", 2),
    ("Proteogenomic characterization of lung adenocarcinoma CPTAC", 2),
    ("OncoSG lung adenocarcinoma East Asian genomic", 2),
    ("PROGENy perturbation-response genes pathway activity Schubert", 2),
    ("MoNuSAC multi-organ nuclei segmentation classification Verma", 2),
    ("PanNuke histology nuclei instance segmentation Gamper", 2),
    ("ssGSEA systematic RNA interference Barbie KRAS lung", 1),
    ("MSK-IMPACT clinical sequencing lung adenocarcinoma", 2),
]


def main() -> None:
    seen_ids: set[str] = set()
    records = []
    tier_counts: dict[str, int] = {}
    for query, max_r in LANDMARK_QUERIES:
        fetched = fetch_europepmc_literature(query, page_size=max_r, timeout=15)
        for rec in fetched:
            if rec.record_id in seen_ids:
                continue
            reconciled_src = reconcile_literature_metadata(rec.source, live_lookup=True, timeout=15)
            rec = rec.model_copy(update={"source": reconciled_src})
            rec = verify_claim_support_span(rec, query)
            if rec.source.verified and rec.source.verification_tier in {
                LiteratureVerificationTier.METADATA_MATCHED,
                LiteratureVerificationTier.CLAIM_SUPPORT_VERIFIED,
            }:
                seen_ids.add(rec.record_id)
                records.append(rec)
                tier = rec.source.verification_tier.value
                tier_counts[tier] = tier_counts.get(tier, 0) + 1

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    lit_path = EVIDENCE_DIR / "literature_corpus.json"
    payload = {
        "synced_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_api": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        "reconciliation_policy": "Exact DOI/PMID upstream EuropePMC lookup with title Jaccard >= 0.70 and year match",
        "n_verified_literature_records": len(records),
        "verification_tier_counts": tier_counts,
        "records": [r.model_dump(mode="json") for r in records],
    }
    lit_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    retriever, ledger = build_default_evidence_engine()
    ledger.save()
    vec_meta = retriever.save_vector_index()
    print(
        json.dumps(
            {
                "literature_records_reconciled": len(records),
                "verification_tier_counts": tier_counts,
                "ledger_integrity": ledger.verify_integrity(),
                "vector_index_meta": {k: v for k, v in vec_meta.items() if k != "record_ids"},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
