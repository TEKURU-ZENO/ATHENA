"""ATHENA Phase 5 Completion Tests: FAISS Index, Live Literature, Structured LLM, OS Subprocess Sandbox, UI & Audits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from athena_api.main import serve_observatory_ui
from athena_contracts import DatasetRole
from athena_intelligence.evidence_engine import build_default_evidence_engine
from athena_intelligence.experiment_designer import design_experiment_specification
from athena_intelligence.falsification_engine import execute_and_falsify
from athena_intelligence.hypothesis_engine import generate_hypothesis_from_question
from athena_intelligence.llm_provider import (
    CitationIntegrityError,
    DeterministicGroundedProvider,
    StructuredSynthesisOutput,
    verify_output_citations,
)
from athena_registry import evaluate_capability_gates

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


def test_p5_literature_sync_and_vector_index_persistence(tmp_path: Path) -> None:
    """Synced Europe PMC literature is indexed in evidence ledger and vector index metadata persists cleanly."""
    lit_path = ARTIFACTS / "evidence" / "literature_corpus.json"
    assert lit_path.exists()
    lit = json.loads(lit_path.read_text(encoding="utf-8"))
    assert lit["n_verified_literature_records"] >= 10

    retriever, ledger = build_default_evidence_engine()
    integ = ledger.verify_integrity()
    assert integ["hash_chain_valid"] is True
    assert integ["n_verified_records"] >= 120

    meta = retriever.save_vector_index(output_dir=tmp_path)
    assert meta["n_vectors"] == integ["n_records"]
    assert (tmp_path / "evidence_faiss_meta.json").exists()

    res = retriever.retrieve("PROGENy pathway activity lung adenocarcinoma", top_k=5, verified_only=True)
    assert res["n_returned"] >= 1
    assert "vector_index_backend" in res
    assert "reranker_backend" in res


def test_p5_structured_llm_provider_citation_integrity() -> None:
    """Structured LLM provider validates Pydantic output and blocks hallucinated EvidenceRecord IDs."""
    retriever, ledger = build_default_evidence_engine()
    verified_pool = [r for r in ledger.records.values() if r.source.verified][:5]

    prov = DeterministicGroundedProvider()
    out = prov.synthesize("Summarize PI3K pathway concordance", verified_pool)
    assert out.schema_validated is True
    assert len(out.cited_evidence_ids) >= 1
    assert set(out.cited_evidence_ids) <= {r.record_id for r in verified_pool}

    hallucinated = StructuredSynthesisOutput(
        summary="Fabricated citation test",
        cited_evidence_ids=["FAKE::NONEXISTENT::999"],
        provider_name="adversarial_test",
    )
    with pytest.raises(CitationIntegrityError):
        verify_output_citations(hallucinated, verified_pool)


def test_p5_os_subprocess_sandbox_execution(tmp_path: Path) -> None:
    """P5.4 isolated OS subprocess sandbox runs deterministic runners and emits identical verdicts."""
    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        retriever=retriever,
        ledger=ledger,
    )
    spec = design_experiment_specification(
        hyp,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        runner_id="molecular_pathway_disagreement_audit",
        seed=42,
    )
    rcpt_inproc, rep_inproc = execute_and_falsify(spec, session_id="INPROC", use_subprocess_sandbox=False, output_dir=tmp_path / "inproc")
    rcpt_sub, rep_sub = execute_and_falsify(spec, session_id="SUBPROC", use_subprocess_sandbox=True, output_dir=tmp_path / "subproc")
    assert rep_sub.verdict == rep_inproc.verdict
    assert rcpt_sub.output_sha256 == rcpt_inproc.output_sha256


def test_p5_web_ui_workbench_and_phase5_scientific_audits() -> None:
    """Web UI exposes Phase 5 Research Assistant workbench while keeping Phase 2 markers and locked gates intact."""
    html = serve_observatory_ui().body.decode("utf-8")
    assert "PHASE 2 AUDITED" in html
    assert "Phase 5 Scientific Intelligence Workbench" in html
    assert "/api/v1/assistant/query" in html
    assert "/api/v1/memory/lineage" in html
    assert "GLOBAL WS5 LOCKED" in html

    # Verify all four scientific audit artifacts & controlled-access protocol exist and preserve honest locks
    pi3k = json.loads((ARTIFACTS / "p5_h2_1_pi3k_pathway_resolution.json").read_text(encoding="utf-8"))
    assert pi3k["unsigned_sign_mixing_was_root_cause"] is True
    assert pi3k["pi3k_delta_spearman_r"] > 0.25

    path_audit = json.loads((ARTIFACTS / "p5_h3_1_pathology_failure_decomposition.json").read_text(encoding="utf-8"))
    assert path_audit["unlocks_pathology_or_spatial_gates"] is False
    assert path_audit["gdc_wsi_mpp_metadata_audit"]["slides_with_native_mpp_field"] == 0

    ext2 = json.loads((ARTIFACTS / "p5_h4_1_second_external_transport_report.json").read_text(encoding="utf-8"))
    assert ext2["overlapping_patients_with_prior_cohorts"] == 0
    assert ext2["criteria"]["ibs_below_km_null"] is True

    crl = json.loads((ARTIFACTS / "p5_h5_1_causal_and_rl_validity_audit.json").read_text(encoding="utf-8"))
    assert "AT50" in crl["simulator_reward_and_support_landscape"]
    assert (ROOT / "docs" / "PHASE5_DATA_ACCESS_PROTOCOL.md").exists()

    # Honest capability gates remain locked
    caps = evaluate_capability_gates()["capabilities"]
    assert caps["PATHOLOGY_PHENOTYPING_VALIDATED"]["active"] is False
    assert caps["SPATIAL_REPRESENTATION_VALIDATED"]["active"] is False
    assert caps["MECHANISTIC_INFERENCE_VALIDATED"]["active"] is False
    assert caps["POLICY_EVALUATION_VALIDATED"]["active"] is False
    assert caps["SCIENTIFIC_AUTONOMY_ENABLED"]["active"] is False
