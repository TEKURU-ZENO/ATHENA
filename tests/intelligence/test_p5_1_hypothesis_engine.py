"""ATHENA Phase 5.1 Acceptance Suite (P5-101..P5-118): Hypothesis Quality & Scientific Criticism.

Covers blueprint exit gate #2: `test_hypothesis_quality`.
"""

from __future__ import annotations

from athena_intelligence.evidence_engine import build_default_evidence_engine
from athena_intelligence.hypothesis_engine import (
    detect_duplicate_hypothesis,
    generate_hypothesis_from_conflict,
    generate_hypothesis_from_failed_experiment,
    generate_hypothesis_from_question,
    generate_hypothesis_from_residual,
    validate_hypothesis_for_registration,
)
from athena_intelligence.scientific_memory import build_default_scientific_memory


def test_hypothesis_quality() -> None:
    """Exit Gate #2: hypotheses carry competing/confounder alternatives, predictions, falsification, and duplicate blocking."""
    retriever, ledger = build_default_evidence_engine()
    memory = build_default_scientific_memory()

    # 1. Researcher question trigger (P5-108)
    q, hyp = generate_hypothesis_from_question(
        "Why does PI3K_AKT_mTOR pathway concordance disagree between ssGSEA and PROGENy after harmonization?",
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    assert q.trigger_source == "researcher"
    assert hyp.status == "READY_FOR_DESIGN"
    assert len(hyp.falsification_criteria) >= 1
    assert len(hyp.predictions) >= 1
    assert len(hyp.primary_mechanism.supporting_evidence_ids) >= 1
    assert hyp.primary_mechanism.biological_plausibility_score > 0.0
    alt_types = {a.confounder_type for a in hyp.alternatives}
    assert "biological_alternative" in alt_types
    assert len(alt_types - {"biological_alternative"}) >= 1
    assert 0.0 < hyp.feasibility_score <= 1.0
    assert 0.0 < hyp.info_gain_score <= 1.0

    # 2. Unexplained model residual trigger (P5-109)
    q_res, hyp_res = generate_hypothesis_from_residual(
        "Stage III-IV discrimination drop",
        "Pooled OOF C-index drops substantially inside Stage III-IV LUAD stratum.",
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    assert q_res.trigger_source == "model_residual"
    assert hyp_res.status == "READY_FOR_DESIGN"

    # 3. Contradictory evidence trigger (P5-110)
    pi3k_conf = ledger.conflicts["CONF::METHOD::PI3K_AKT_mTOR_Pathway"]
    q_conf, hyp_conf = generate_hypothesis_from_conflict(
        pi3k_conf,
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    assert q_conf.trigger_source == "evidence_conflict"
    assert hyp_conf.status == "READY_FOR_DESIGN"
    assert hyp_conf.info_gain_score >= hyp.info_gain_score * 0.7

    # 4. Near-duplicate of prior FAILED hypothesis without novelty MUST be blocked (P5-111, P5-112)
    dup = detect_duplicate_hypothesis(
        "HoVerPhenotypeNet multi-class pathology on untouched MoNuSAC-2020-TEST improved over H1.3 but missed >+0.03 margin",
        mechanism_text="cross_organ_domain_shift instance_vs_phenotype_coupling",
        distinguishing_novelty_note="",
        memory_records=memory.records,
        similarity_threshold=0.45,
    )
    assert dup["duplicate_blocked"] is True

    _, hyp_dup_blocked = generate_hypothesis_from_failed_experiment(
        "H1.3",
        new_distinguishing_mechanism="",
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    assert hyp_dup_blocked.duplicate_blocked is True
    assert hyp_dup_blocked.status == "BLOCKED_DUPLICATE"

    # With a substantive distinguishing mechanism, successor is permitted
    _, hyp_novel = generate_hypothesis_from_failed_experiment(
        "H1.3",
        new_distinguishing_mechanism=(
            "Decouple nuclear instance boundary distance maps from lung-specific stain-invariant phenotype heads "
            "using explicit Dead-class focal loss on newly curated lung-only annotations."
        ),
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    assert hyp_novel.duplicate_blocked is False
    assert hyp_novel.status == "READY_FOR_DESIGN"

    # 5. Hard-block registration when falsification criteria or confounders are absent (P5-118)
    unfalsifiable = hyp.model_copy(update={"falsification_criteria": []})
    ok, reasons = validate_hypothesis_for_registration(unfalsifiable)
    assert ok is False
    assert any("UNFALSIFIABLE" in r for r in reasons)

    no_confounder = hyp.model_copy(
        update={"alternatives": [a for a in hyp.alternatives if a.confounder_type == "biological_alternative"]}
    )
    ok_c, reasons_c = validate_hypothesis_for_registration(no_confounder)
    assert ok_c is False
    assert any("MISSING_CONFOUNDER_ALTERNATIVE" in r for r in reasons_c)
