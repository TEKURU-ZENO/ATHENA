"""Phase 5.0 (P5-001..P5-012) Evidence & Knowledge Intelligence Engine Tests.

Verifies:
- Unified EvidenceRecord, EvidenceSource, EvidenceClaim, EvidenceRelationship, EvidenceConflict contracts.
- Structured KG retrieval and KG-to-EvidenceRecord export.
- Literature metadata normalization and DOI/PMID/SHA-256 source verification.
- Four-channel hybrid retrieval (BM25 + dense cosine + structured + KG traversal) with RRF.
- Contradictory-evidence detection (PI3K_AKT_mTOR, H3.3 vs P4-H3.2, H4.2 vs H4.3, P4-H1.1, KG caveats).
- Unsupported-claim refusal (`UNSUPPORTED_REFUSED`) & conservative provenance assignment.
- Append-only SHA-256-chained VersionedEvidenceLedger persistence & tamper detection.
- Read-only Phase 5.0 API routes while proving global WS5 remains locked at HTTP 423.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from athena_api.main import (
    EvidenceQueryRequest,
    get_evidence_claim_lineage,
    get_evidence_ledger_summary,
    invoke_scientific_intelligence,
    query_scientific_evidence,
)
from athena_contracts import (
    EvidenceQualityTier,
    EvidenceSource,
    EvidenceSourceType,
    ProvenanceOrigin,
)
from athena_intelligence.evidence_engine import (
    VersionedEvidenceLedger,
    build_default_evidence_engine,
    build_verified_claim,
    detect_evidence_conflicts,
    normalize_literature_record,
    verify_evidence_source,
)
from athena_knowledge import build_typed_knowledge_graph


def test_p5_003_and_004_kg_structured_retrieval_and_evidence_export() -> None:
    kg = build_typed_knowledge_graph()
    egfr_hits = kg.structured_retrieve(query="EGFR", disease="LUAD")
    assert len(egfr_hits) >= 3
    assert any(h["edge"]["relation_type"] == "PARTICIPATES_IN_PATHWAY" for h in egfr_hits)

    drug_hits = kg.structured_retrieve(relation_type="INHIBITS_OR_TARGETS", min_strength="moderate")
    assert len(drug_hits) >= 10

    records = kg.export_evidence_records()
    assert len(records) == len(kg.edges)
    assert all(r.source.verified for r in records)
    assert all(r.source.source_type == EvidenceSourceType.CURATED_DB for r in records)


def test_p5_005_and_007_literature_normalization_and_source_verification() -> None:
    good_lit = normalize_literature_record(
        {
            "pmid": "29625050",
            "doi": "10.1016/j.cell.2018.03.035",
            "title": "Oncogenic Signaling Pathways in The Cancer Genome Atlas",
            "pubYear": "2018",
            "journalTitle": "Cell",
            "authorString": "Sanchez-Vega F et al.",
            "abstractText": "Comprehensive analysis of ten canonical oncogenic signaling pathways across TCGA.",
            "isOpenAccess": "Y",
        }
    )
    assert good_lit.source.verified is True
    assert good_lit.quality_tier == EvidenceQualityTier.MODERATE
    assert good_lit.structured_facts["reproduced_by_athena"] is False
    assert "NOT independently reproduced by ATHENA" in good_lit.excerpt

    bad_lit = normalize_literature_record({"identifier": "not-a-doi", "title": ""})
    assert bad_lit.source.verified is False
    assert bad_lit.quality_tier == EvidenceQualityTier.UNVERIFIED

    # Tampered SHA-256 on an ATHENA artifact must fail source verification
    tampered = verify_evidence_source(
        EvidenceSource(
            source_id="ART::tampered",
            source_type=EvidenceSourceType.ATHENA_ARTIFACT,
            identifier="artifacts/h2_3_longitudinal_report.json",
            sha256_or_version="0" * 64,
        )
    )
    assert tampered.verified is False
    assert "SHA-256 mismatch" in tampered.verification_note

    valid_art = verify_evidence_source(
        EvidenceSource(
            source_id="ART::h2_3",
            source_type=EvidenceSourceType.ATHENA_ARTIFACT,
            identifier="artifacts/h2_3_longitudinal_report.json",
        )
    )
    assert valid_art.verified is True
    assert len(valid_art.sha256_or_version) == 64


def test_p5_006_008_010_hybrid_retrieval_conflicts_and_claim_refusal() -> None:
    retriever, ledger = build_default_evidence_engine()
    integrity = ledger.verify_integrity()
    assert integrity["hash_chain_valid"] is True
    assert integrity["all_supported_claims_traced"] is True
    assert integrity["n_verified_records"] >= 90

    # Hybrid retrieval surfaces relevant ATHENA molecular & conflict records
    res = retriever.retrieve("PI3K_AKT_mTOR pathway harmonization KEAP1", top_k=6)
    top_ids = [item["record"]["record_id"] for item in res["results"]]
    assert "ATHENA::p4_h3_1_molecular_report" in top_ids
    conflict_ids = {c["conflict_id"] for c in res["related_conflicts"]}
    assert "CONF::METHOD::PI3K_AKT_mTOR_Pathway" in conflict_ids

    # All core cross-workstream empirical conflicts are detected automatically
    all_conflicts = {c.conflict_id for c in detect_evidence_conflicts(list(ledger.records.values()))}
    assert "CONF::METHOD::PI3K_AKT_mTOR_Pathway" in all_conflicts
    assert "CONF::COHORT::SURVIVAL_SLOPE_TRANSPORT" in all_conflicts
    assert "CONF::METRIC::RL_STABILITY_VS_DEGENERACY" in all_conflicts
    assert "CONF::POWER::MONUSAC_GAIN_VS_DOMAIN_SHIFT" in all_conflicts

    # Unsupported claim (zero verified supporting records) MUST be refused
    unverified_rec = normalize_literature_record({"identifier": "bad", "title": ""})
    refused = build_verified_claim(
        claim_id="CLAIM::UNSUPPORTED",
        statement="Unsupported claim asserting clinical efficacy.",
        claim_type="observed",
        supporting_records=[unverified_rec],
    )
    assert refused.validation_status == "UNSUPPORTED_REFUSED"
    assert refused.confidence == 0.0
    assert refused.supporting_record_ids == []

    # Conflicted claim lowers confidence and carries CONFLICTED status
    conflicted = ledger.claims["CLAIM::TRANSPORT_P4_H3_2"]
    assert conflicted.validation_status == "CONFLICTED"
    assert "ATHENA::h3_3_transport_report" in conflicted.contradicting_record_ids


def test_p5_012_ledger_persistence_and_tamper_detection(tmp_path: Path) -> None:
    _, ledger = build_default_evidence_engine()
    out = ledger.save(tmp_path / "evidence_ledger.json")
    loaded = VersionedEvidenceLedger.load(out)
    assert loaded.verify_integrity()["hash_chain_valid"] is True

    # Tampering with a revision hash breaks the hash chain
    raw = json.loads(out.read_text(encoding="utf-8"))
    raw["revision_chain"][0]["payload_sha256"] = "f" * 64
    out.write_text(json.dumps(raw), encoding="utf-8")
    tampered = VersionedEvidenceLedger.load(out)
    assert tampered.verify_integrity()["hash_chain_valid"] is False


def test_p5_0_api_routes_work_and_global_ws5_remains_locked_423() -> None:
    q_resp = query_scientific_evidence(EvidenceQueryRequest(query="Protocol A-Shrunk external LUAD survival IBS", top_k=5))
    assert q_resp["access_scope"] == "READ_ONLY_EVIDENCE_RETRIEVAL"
    assert q_resp["n_returned"] >= 1
    assert any(item["record"]["record_id"] == "ATHENA::p4_h3_2_transport_report" for item in q_resp["results"])

    ledger_resp = get_evidence_ledger_summary()
    assert ledger_resp["integrity"]["hash_chain_valid"] is True
    assert len(ledger_resp["claims"]) >= 6

    lineage = get_evidence_claim_lineage("CLAIM::LONGITUDINAL_H2_3")
    assert lineage["claim"]["validation_status"] == "VERIFIED_SUPPORTED"
    assert len(lineage["supporting_records"]) >= 1

    # Global WS5 lockout MUST remain untouched at HTTP 423
    with pytest.raises(HTTPException) as exc_info:
        invoke_scientific_intelligence()
    assert exc_info.value.status_code == 423
