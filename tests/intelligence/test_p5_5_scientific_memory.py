"""ATHENA Phase 5.5 Acceptance Suite (P5-501..P5-512): Negative-Result Retention & Memory Integrity.

Covers blueprint exit gate #6: `test_negative_result_retention`.
"""

from __future__ import annotations

from pathlib import Path

from athena_contracts import DatasetRole
from athena_intelligence.evidence_engine import build_default_evidence_engine
from athena_intelligence.experiment_designer import design_experiment_specification
from athena_intelligence.falsification_engine import execute_and_falsify
from athena_intelligence.hypothesis_engine import detect_duplicate_hypothesis, generate_hypothesis_from_question
from athena_intelligence.scientific_memory import ScientificMemoryStore, build_default_scientific_memory


def test_negative_result_retention(tmp_path: Path) -> None:
    """Exit Gate #6: failed runs persist immutably in hash-chained ScientificMemory and surface during later proposals."""
    store = build_default_scientific_memory()
    integ = store.verify_memory_integrity()
    assert integ["hash_chain_valid"] is True
    assert integ["negative_results_count"] >= 8  # H1.1, H1.2, H1.3, H3.1, H3.3, H4.3, P4-H1.1, P4-H1.2, P4-H2.1, P4-H2.2

    # Historical failed results queryable by verdict, dataset, and keyword
    failed_pannuke = store.query_lineage(verdict="FAILED", consumed_dataset="PANNUKE-FOLD3")
    assert any(r.hypothesis_id == "H1.3" for r in failed_pannuke)

    # Run a real failing survival experiment and record permanently into ScientificMemoryStore
    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Test whether omics adds survival C-index discrimination beyond clinical baseline in LUAD",
        retriever=retriever,
        ledger=ledger,
        memory_records=store.records,
    )
    spec = design_experiment_specification(
        hyp,
        dataset_requests=[("TCGA-CPTAC-LUAD-DISCOVERY", DatasetRole.CALIBRATION_CV.value)],
        runner_id="survival_clinical_vs_omics_bootstrap",
        seed=42,
    )
    receipt, report = execute_and_falsify(spec, session_id="TEST-MEM-NEG", output_dir=tmp_path / "falsification")
    assert report.verdict == "FAILED"

    mem_rec = store.record_experiment_outcome(hypothesis=hyp, spec=spec, receipt=receipt, report=report)
    assert mem_rec.verdict == "FAILED"
    assert mem_rec.falsification_report_id == report.report_id
    assert store.verify_memory_integrity()["hash_chain_valid"] is True

    # Save & reload round-trip preserves SHA-256 chain
    mem_file = store.save(tmp_path / "memory_ledger.json")
    reloaded = ScientificMemoryStore.load(mem_file)
    assert reloaded.verify_memory_integrity()["hash_chain_valid"] is True
    assert any(r.memory_id == mem_rec.memory_id for r in reloaded.query_lineage(verdict="FAILED"))

    # Newly recorded negative result surfaces during subsequent duplicate detection
    dup = detect_duplicate_hypothesis(
        f"{hyp.hypothesis_id} {mem_rec.failed_architecture_or_method} {mem_rec.failure_diagnosis}",
        distinguishing_novelty_note="",
        memory_records=reloaded.records,
        similarity_threshold=0.45,
    )
    assert dup["duplicate_blocked"] is True
    assert mem_rec.memory_id in dup["most_similar_hypothesis_id"]

    # Governed evolution proposal preserves immutable parent verdict
    evo = reloaded.propose_hypothesis_evolution(
        mem_rec.memory_id,
        proposed_new_mechanism="Evaluate subgroup-stratified pathway features on a newly accrued external cohort.",
    )
    assert evo["parent_verdict_preserved"] == "FAILED"
    assert "immutable" in evo["governance_rule"].lower()

    # Tamper detection catches any retroactive mutation of a failed verdict
    reloaded.records[-1] = reloaded.records[-1].model_copy(update={"verdict": "PASSED"})
    tampered_check = reloaded.verify_memory_integrity()
    assert tampered_check["hash_chain_valid"] is False
    assert len(tampered_check["broken_indices"]) >= 1
