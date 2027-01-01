"""ATHENA Phase 5.1 (P5-101..P5-118): Hypothesis Generation & Scientific Criticism Engine.

Implements:
- P5-108: Hypothesis generation from researcher questions.
- P5-109: Hypothesis generation from unexplained model residuals.
- P5-110: Hypothesis generation from P5.0 EvidenceConflicts.
- P5-111: Hypothesis generation from prior failed experiments (requiring a new distinguishing mechanism).
- P5-112: Duplicate & near-duplicate detection against registered hypotheses and scientific memory.
- P5-113 / P5-114: Biological plausibility scoring against athena_knowledge & mechanism evidence backing.
- P5-115 / P5-116: Mandatory competing biological & explicit confounder alternatives.
- P5-117: Feasibility & information-gain scoring under live capability gates.
- P5-118: Hard registration block whenever falsification criteria, confounder alternatives, or novelty fail.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from athena_contracts import (
    AlternativeExplanation,
    EvidenceConflict,
    EvidenceRecord,
    FalsificationCriterion,
    HypothesisStatus,
    MechanisticExplanation,
    PredictedObservation,
    ProvenanceOrigin,
    RequiredEvidence,
    ResearchQuestion,
    ScientificHypothesis,
    ScientificMemoryRecord,
)
from athena_intelligence.evidence_engine import (
    HybridEvidenceRetriever,
    VersionedEvidenceLedger,
    build_default_evidence_engine,
)
from athena_knowledge import BiologicalKnowledgeGraph, build_typed_knowledge_graph
from athena_registry import evaluate_capability_gates, load_hypothesis_registry

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

# Canonical domain entities recognised across ATHENA KG & LUAD cohorts
_KNOWN_ENTITIES = (
    "EGFR",
    "KRAS",
    "TP53",
    "STK11",
    "KEAP1",
    "ALK",
    "ROS1",
    "MET",
    "BRAF",
    "PI3K_AKT_mTOR",
    "MAPK_RTK_RAS",
    "NRF2_Oxidative_Stress",
    "Cell_Cycle_P53",
    "Immune_Checkpoint",
    "TGF_Beta_EMT",
    "CD8_T_cell",
    "Macrophage",
    "Fibroblast",
    "Necrotic_Dead",
    "Tumour_Epithelial",
    "Stage",
    "TCGA-LUAD",
    "CPTAC-LUAD",
    "OncoSG",
    "MSKCC",
    "MoNuSAC",
    "PanNuke",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _short_id(prefix: str, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8].upper()
    return f"{prefix}-{digest}"


def _extract_entities(text: str) -> list[str]:
    low = text.lower()
    found = [ent for ent in _KNOWN_ENTITIES if ent.lower() in low]
    return found or ["LUAD_Cohort_Feature"]


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


# ------------------------------------------------------------------ P5-112 Duplicate / Near-Duplicate Detection

def detect_duplicate_hypothesis(
    statement: str,
    *,
    mechanism_text: str = "",
    distinguishing_novelty_note: str = "",
    memory_records: list[ScientificMemoryRecord] | None = None,
    hypotheses_dir: Path | None = None,
    similarity_threshold: float = 0.68,
) -> dict[str, Any]:
    """Check a proposed hypothesis against all registered hypotheses and scientific memory (P5-112).

    A near-duplicate of a prior FAILED hypothesis without a substantive distinguishing mechanism
    is blocked (`duplicate_blocked = True`) so ATHENA cannot endlessly re-propose already-failed recipes.
    """
    registry = load_hypothesis_registry(hypotheses_dir)
    candidates: list[tuple[str, str, str]] = []
    for hid, spec in sorted(registry.items()):
        corpus_text = f"{spec.title} {spec.statement} {spec.failure_interpretation}".strip()
        candidates.append((hid, corpus_text, spec.status.value))

    for rec in memory_records or []:
        corpus_text = (
            f"{rec.hypothesis_id} {rec.failed_architecture_or_method} "
            f"{rec.failure_diagnosis} {' '.join(rec.identified_confounders)}"
        ).strip()
        candidates.append((f"MEM::{rec.memory_id}::{rec.hypothesis_id}", corpus_text, rec.verdict))

    if not candidates:
        return {
            "duplicate_similarity_max": 0.0,
            "most_similar_hypothesis_id": "",
            "most_similar_status": "",
            "duplicate_blocked": False,
            "reason": "No prior hypotheses or memory records to compare against.",
        }

    query_text = f"{statement} {mechanism_text}".strip()
    texts = [query_text] + [c[1] for c in candidates]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(texts)
    cos_sims = cosine_similarity(mat[0:1], mat[1:])[0]

    q_toks = _tokenize(query_text)
    best_score = 0.0
    best_id = ""
    best_status = ""
    for (cid, ctext, cstatus), cos_s in zip(candidates, cos_sims):
        c_toks = _tokenize(ctext)
        jacc = len(q_toks & c_toks) / max(len(q_toks | c_toks), 1)
        combined = float(0.75 * cos_s + 0.25 * jacc)
        if combined > best_score:
            best_score = combined
            best_id = cid
            best_status = cstatus

    has_novelty = len(distinguishing_novelty_note.strip()) >= 25
    is_prior_failed = best_status.upper() in {"FAILED", HypothesisStatus.FAILED.value}
    blocked = bool(best_score >= similarity_threshold and (is_prior_failed or best_score >= 0.85) and not has_novelty)
    reason = (
        f"Blocked as near-duplicate of {best_id} (status={best_status}, similarity={best_score:.3f}) "
        f"without a distinguishing mechanism (>= 25 chars)."
        if blocked
        else f"Closest prior record {best_id} (status={best_status}, similarity={best_score:.3f}); novelty check passed."
    )
    return {
        "duplicate_similarity_max": round(min(1.0, max(0.0, best_score)), 4),
        "most_similar_hypothesis_id": best_id,
        "most_similar_status": best_status,
        "duplicate_blocked": blocked,
        "reason": reason,
    }


# ------------------------------------------------------------------ P5-113 / P5-114 Biological Plausibility & Evidence Backing

def assess_biological_plausibility(
    mechanism_text: str,
    entities: list[str],
    *,
    retriever: HybridEvidenceRetriever | None = None,
    ledger: VersionedEvidenceLedger | None = None,
    kg: BiologicalKnowledgeGraph | None = None,
) -> MechanisticExplanation:
    """Ground a mechanistic explanation in athena_knowledge and verified P5.0 EvidenceRecords (P5-113, P5-114)."""
    if retriever is None or ledger is None:
        retriever, ledger = build_default_evidence_engine()
    graph = kg or retriever.kg or build_typed_knowledge_graph()

    kg_edge_ids: list[str] = []
    matched_entities: list[str] = []
    for ent in entities:
        hits = graph.structured_retrieve(query=ent)
        for item in hits[:4]:
            edge = item["edge"]
            eid = f"KG::{edge['source_id']}->{edge['relation_type']}->{edge['target_id']}"
            if eid not in kg_edge_ids:
                kg_edge_ids.append(eid)
        if hits:
            matched_entities.append(ent)

    retrieval = retriever.retrieve(f"{mechanism_text} {' '.join(entities)}", top_k=6, verified_only=True)
    sup_ids = [
        item["record"]["record_id"]
        for item in retrieval.get("results", [])
        if item.get("record", {}).get("source", {}).get("verified")
    ]

    kg_component = min(0.50, 0.15 * len(kg_edge_ids))
    ev_component = min(0.45, 0.12 * len(sup_ids))
    plausibility = round(min(0.95, 0.05 + kg_component + ev_component), 4)
    rationale = (
        f"Grounded in {len(kg_edge_ids)} curated/observed KG edge(s) covering {matched_entities or ['general LUAD']} "
        f"and {len(sup_ids)} verified P5.0 evidence record(s). "
        f"Plausibility reflects biological grounding only — never experimental confirmation."
    )
    return MechanisticExplanation(
        explanation_id=_short_id("MECH", f"{mechanism_text}:{'|'.join(entities)}"),
        mechanism_text=mechanism_text,
        pathway_or_feature_entities=entities,
        supporting_evidence_ids=sup_ids[:6],
        kg_edge_ids=kg_edge_ids[:8],
        biological_plausibility_score=plausibility,
        plausibility_rationale=rationale,
    )


# ------------------------------------------------------------------ P5-115 / P5-116 Competing Hypotheses & Confounder Alternatives

def generate_competing_and_confounder_alternatives(
    question_prompt: str,
    entities: list[str],
    supporting_evidence_ids: list[str],
) -> list[AlternativeExplanation]:
    """Always emit at least one competing biological mechanism AND explicit confounder alternatives (P5-115, P5-116)."""
    low = question_prompt.lower()
    alts: list[AlternativeExplanation] = [
        AlternativeExplanation(
            explanation_id=_short_id("ALT-BIO", question_prompt),
            mechanism_text=(
                f"Competing biological explanation: observed signal among {', '.join(entities)} may reflect "
                f"downstream tumour proliferation/microenvironment composition rather than a direct causal driver."
            ),
            pathway_or_feature_entities=list(entities),
            supporting_evidence_ids=supporting_evidence_ids[:3],
            confounder_type="biological_alternative",
        ),
        AlternativeExplanation(
            explanation_id=_short_id("ALT-STAGE", question_prompt),
            mechanism_text=(
                "Stage / baseline-risk confounder: apparent predictive or biological association may be driven "
                "primarily by clinical AJCC stage distribution or cohort baseline event-rate differences."
            ),
            pathway_or_feature_entities=["Stage", "TCGA-LUAD", "CPTAC-LUAD"],
            supporting_evidence_ids=supporting_evidence_ids[:2],
            confounder_type="stage",
        ),
    ]

    if any(k in low for k in ("pathway", "rna", "omics", "harmoniz", "pi3k", "batch", "expression", "cnv")):
        alts.append(
            AlternativeExplanation(
                explanation_id=_short_id("ALT-HARM", question_prompt),
                mechanism_text=(
                    "Harmonization / assay-artifact confounder: cross-cohort ComBat/quantile harmonization or "
                    "gene-set sign mismatch between ssGSEA and directional PROGENy weights may induce technical "
                    "variance or invert pathway scores."
                ),
                pathway_or_feature_entities=list(entities),
                supporting_evidence_ids=supporting_evidence_ids[:3],
                confounder_type="harmonization_leak",
            )
        )
    elif any(k in low for k in ("wsi", "stain", "nuclei", "monusac", "pannuke", "spatial", "pathology")):
        alts.append(
            AlternativeExplanation(
                explanation_id=_short_id("ALT-ASSAY", question_prompt),
                mechanism_text=(
                    "Scanner / stain / cross-organ domain-shift confounder: performance shifts may arise from "
                    "scanner magnification differences (uncalibrated MPP), stain protocols, or pan-organ label drift."
                ),
                pathway_or_feature_entities=["MoNuSAC", "PanNuke", "TCGA-LUAD"],
                supporting_evidence_ids=supporting_evidence_ids[:3],
                confounder_type="assay_artifact",
            )
        )
    else:
        alts.append(
            AlternativeExplanation(
                explanation_id=_short_id("ALT-BATCH", question_prompt),
                mechanism_text=(
                    "Cohort batch / ascertainment confounder: differences across source cohorts (TCGA vs CPTAC "
                    "vs external LUAD cohorts) may reflect institutional ascertainment, follow-up cadence, or assay batch."
                ),
                pathway_or_feature_entities=["TCGA-LUAD", "CPTAC-LUAD"],
                supporting_evidence_ids=supporting_evidence_ids[:2],
                confounder_type="cohort_batch",
            )
        )
    return alts


# ------------------------------------------------------------------ P5-117 Feasibility & Information Gain Scoring

def score_feasibility_and_info_gain(
    *,
    required_evidence: list[RequiredEvidence],
    has_conflict_trigger: bool,
    plausibility_score: float,
    duplicate_similarity_max: float,
) -> tuple[float, float]:
    """Compute bounded feasibility and information-gain scores using live capability gates (P5-117)."""
    cap_report = evaluate_capability_gates()
    active_caps = set(cap_report.get("active_capabilities", []))

    needed_caps = {c for req in required_evidence for c in req.required_capability_gates}
    if not needed_caps:
        cap_ratio = 0.85
    else:
        cap_ratio = len(needed_caps & active_caps) / len(needed_caps)

    data_penalty = 0.0
    for req in required_evidence:
        if "LONGITUDINAL_RECIST_DOSING" in req.required_dataset_role.upper():
            data_penalty = max(data_penalty, 0.55)

    feasibility = round(max(0.05, min(0.95, 0.25 + 0.65 * cap_ratio - data_penalty)), 4)
    novelty_bonus = max(0.0, 1.0 - duplicate_similarity_max)
    conflict_bonus = 0.20 if has_conflict_trigger else 0.0
    info_gain = round(max(0.05, min(0.98, 0.30 * plausibility_score + 0.45 * novelty_bonus + conflict_bonus + 0.08)), 4)
    return feasibility, info_gain


# ------------------------------------------------------------------ P5-118 Hard Registration Gate

def validate_hypothesis_for_registration(hypothesis: ScientificHypothesis) -> tuple[bool, list[str]]:
    """Hard-block hypothesis registration whenever falsification criteria, confounders, or novelty are absent (P5-118)."""
    reasons: list[str] = []
    if not hypothesis.falsification_criteria:
        reasons.append("UNFALSIFIABLE: at least one explicit FalsificationCriterion is mandatory before registration.")
    if not hypothesis.predictions:
        reasons.append("NO_PREDICTIONS: at least one quantitative PredictedObservation is required.")
    confounder_types = {a.confounder_type for a in hypothesis.alternatives}
    if not hypothesis.alternatives or not (confounder_types - {"biological_alternative"}):
        reasons.append(
            "MISSING_CONFOUNDER_ALTERNATIVE: at least one non-causal confounder alternative "
            "(stage, cohort_batch, assay_artifact, or harmonization_leak) is mandatory."
        )
    if not hypothesis.primary_mechanism.supporting_evidence_ids:
        reasons.append("UNGROUNDED_MECHANISM: primary mechanism lacks verified supporting_evidence_ids.")
    if hypothesis.duplicate_blocked:
        reasons.append(
            f"DUPLICATE_BLOCKED: near-duplicate of {hypothesis.most_similar_hypothesis_id} "
            f"(similarity={hypothesis.duplicate_similarity_max:.3f}) without a new distinguishing mechanism."
        )
    return len(reasons) == 0, reasons


# ------------------------------------------------------------------ P5-108..P5-111 Four Triggered Hypothesis Generators

def _assemble_hypothesis(
    *,
    question: ResearchQuestion,
    title: str,
    statement: str,
    mechanism_text: str,
    predictions: list[PredictedObservation],
    falsification_criteria: list[FalsificationCriterion],
    required_evidence: list[RequiredEvidence],
    distinguishing_novelty_note: str = "",
    provenance_origins: list[ProvenanceOrigin] | None = None,
    retriever: HybridEvidenceRetriever | None = None,
    ledger: VersionedEvidenceLedger | None = None,
    memory_records: list[ScientificMemoryRecord] | None = None,
) -> ScientificHypothesis:
    if retriever is None or ledger is None:
        retriever, ledger = build_default_evidence_engine()

    entities = _extract_entities(f"{question.prompt} {statement} {mechanism_text}")
    mech = assess_biological_plausibility(mechanism_text, entities, retriever=retriever, ledger=ledger)
    alts = generate_competing_and_confounder_alternatives(
        f"{question.prompt} {statement}", entities, mech.supporting_evidence_ids
    )
    dup = detect_duplicate_hypothesis(
        statement,
        mechanism_text=mechanism_text,
        distinguishing_novelty_note=distinguishing_novelty_note,
        memory_records=memory_records,
    )
    feas, ig = score_feasibility_and_info_gain(
        required_evidence=required_evidence,
        has_conflict_trigger=(question.trigger_source == "evidence_conflict"),
        plausibility_score=mech.biological_plausibility_score,
        duplicate_similarity_max=dup["duplicate_similarity_max"],
    )

    hyp = ScientificHypothesis(
        hypothesis_id=_short_id("P5-HYP", f"{question.question_id}:{statement}"),
        question_id=question.question_id,
        title=title,
        statement=statement,
        trigger_source=question.trigger_source,
        primary_mechanism=mech,
        alternatives=alts,
        predictions=predictions,
        falsification_criteria=falsification_criteria,
        required_evidence=required_evidence,
        duplicate_similarity_max=dup["duplicate_similarity_max"],
        most_similar_hypothesis_id=dup["most_similar_hypothesis_id"],
        duplicate_blocked=dup["duplicate_blocked"],
        distinguishing_novelty_note=distinguishing_novelty_note,
        feasibility_score=feas,
        info_gain_score=ig,
        provenance_origins=provenance_origins
        or [ProvenanceOrigin.OBSERVED_EXTERNAL, ProvenanceOrigin.DERIVED_FROM_OBSERVED],
        status="PROPOSED",
        created_at_utc=_utc_now(),
    )
    ok, reasons = validate_hypothesis_for_registration(hyp)
    if not ok:
        status = "BLOCKED_DUPLICATE" if hyp.duplicate_blocked else "BLOCKED_UNFALSIFIABLE"
    else:
        status = "READY_FOR_DESIGN"
    return hyp.model_copy(update={"status": status, "registration_blocked_reasons": reasons})


def generate_hypothesis_from_question(
    prompt: str,
    *,
    biological_scope: str = "LUAD",
    distinguishing_novelty_note: str = "",
    retriever: HybridEvidenceRetriever | None = None,
    ledger: VersionedEvidenceLedger | None = None,
    memory_records: list[ScientificMemoryRecord] | None = None,
) -> tuple[ResearchQuestion, ScientificHypothesis]:
    """Generate a falsifiable hypothesis from a researcher question (P5-108)."""
    q = ResearchQuestion(
        question_id=_short_id("RQ", f"researcher:{prompt}"),
        prompt=prompt,
        biological_scope=biological_scope,
        trigger_source="researcher",
        created_at_utc=_utc_now(),
    )
    low = prompt.lower()
    if any(k in low for k in ("pi3k", "pathway", "harmoniz", "keap1", "nrf2", "molecular", "rna")):
        title = "Directional Pathway Concordance & Harmonization Preservation in LUAD"
        statement = (
            f"Addressing '{prompt}': directional weighting and negative-control calibration explain cross-method "
            f"pathway divergence (including PI3K_AKT_mTOR r=-0.255) without eroding biological mutation-expression contrasts."
        )
        mechanism = (
            "Directional transcription-factor/downstream target weights in PI3K_AKT_mTOR and KEAP1/NRF2_Oxidative_Stress "
            "separate activating vs inhibitory transcripts that unsigned ssGSEA aggregates together."
        )
        preds = [
            PredictedObservation(
                prediction_id="PRED-MOL-01",
                observable="Signed pathway concordance and mutation-expression preservation across TCGA-LUAD and CPTAC-LUAD",
                expected_direction="increase",
                metric_name="signed_pathway_concordance_r",
                expected_effect_size=">= +0.25 improvement over unsigned ssGSEA on PI3K_AKT_mTOR",
                cohort_or_context="TCGA-LUAD + CPTAC-LUAD multi-assay RNA-seq (n=505)",
                distinguishes_from_alternatives="If harmonization leak causes divergence, raw within-cohort scores will disagree equally.",
            )
        ]
        crits = [
            FalsificationCriterion(
                criterion_id="CRIT-MOL-01",
                metric_name="biological_preservation_rate",
                comparator="ge",
                threshold=0.80,
                p_value_max=0.05,
                description="At least 80% of known driver-expression contrasts preserved after harmonization.",
            ),
            FalsificationCriterion(
                criterion_id="CRIT-MOL-02",
                metric_name="negative_control_false_positive_rate",
                comparator="le",
                threshold=0.10,
                description="Negative-control housekeeping gene-sets do not exhibit spurious differential shift.",
            ),
        ]
        req_ev = [
            RequiredEvidence(
                requirement_id="REQ-MOL-01",
                required_dataset_role="CALIBRATION_CV",
                min_sample_or_events=200,
                required_modalities=["clinical", "rna_expression", "mutation"],
                required_capability_gates=[],
                notes="Uses harmonized TCGA-LUAD + CPTAC-LUAD RNA/mutation assays without touching consumed external survival holdouts.",
            )
        ]
    elif any(k in low for k in ("longitudinal", "ctmc", "response", "timeline", "progression")):
        title = "Stratified Categorical Response Transition Calibration under H2.3 Baseline"
        statement = (
            f"Addressing '{prompt}': covariate-conditioned transition hazard audit against the active H2.3 CTMC "
            f"tests whether subgroup calibration error can be reduced without degrading patient-disjoint NLL."
        )
        mechanism = (
            "Categorical clinical response trajectories (CR/PR/SD/PD) reflect discrete clinical progression states "
            "governed by treatment-response transitions observed in GDC longitudinal follow-ups."
        )
        preds = [
            PredictedObservation(
                prediction_id="PRED-LONG-01",
                observable="Held-out categorical response conformal coverage and paired delta NLL vs H2.3",
                expected_direction="decrease",
                metric_name="delta_nll_vs_h2_3",
                expected_effect_size="<= 0.0 nats with 90% conformal coverage error <= 0.05",
                cohort_or_context="GDC-LONGITUDINAL-FOLLOWUPS patient-disjoint split",
                distinguishes_from_alternatives="Stage-only transition model checks whether stage alone accounts for transition heterogeneity.",
            )
        ]
        crits = [
            FalsificationCriterion(
                criterion_id="CRIT-LONG-01",
                metric_name="conformal_coverage_abs_error",
                comparator="le",
                threshold=0.05,
                description="90% conformal set coverage remains within +-5% on held-out transitions.",
            ),
        ]
        req_ev = [
            RequiredEvidence(
                requirement_id="REQ-LONG-01",
                required_dataset_role="CALIBRATION_CV",
                min_sample_or_events=90,
                required_modalities=["clinical", "longitudinal_response"],
                required_capability_gates=["LONGITUDINAL_STATE_FORECAST_VALIDATED"],
                notes="Strictly categorical longitudinal response states; kinetic tumour growth remains unavailable.",
            )
        ]
    else:
        title = f"Evidence-Grounded LUAD Hypothesis: {prompt[:64].strip()}"
        statement = (
            f"In harmonized LUAD cohorts, testing '{prompt}' yields a statistically verifiable effect "
            f"beyond clinical stage and cohort batch baselines under patient-disjoint cross-validation."
        )
        mechanism = (
            f"Biological entities implicated by '{prompt}' modulate tumour progression or clinical risk "
            f"independently of AJCC stage and institutional cohort ascertainment."
        )
        preds = [
            PredictedObservation(
                prediction_id="PRED-GEN-01",
                observable="Paired out-of-fold discrimination or calibration gain over clinical stage baseline",
                expected_direction="increase",
                metric_name="paired_delta_c_index",
                expected_effect_size=">= +0.02 with 95% paired bootstrap CI excluding 0",
                cohort_or_context="TCGA-LUAD + CPTAC-LUAD discovery CV (n=507, 162 events)",
                distinguishes_from_alternatives="Stage-only and cohort-stratified baselines isolate stage/batch confounding.",
            )
        ]
        crits = [
            FalsificationCriterion(
                criterion_id="CRIT-GEN-01",
                metric_name="paired_delta_c_index",
                comparator="ge",
                threshold=0.02,
                p_value_max=0.05,
                description="Paired patient-level C-index improvement >= +0.02 with p <= 0.05 over clinical baseline.",
            )
        ]
        req_ev = [
            RequiredEvidence(
                requirement_id="REQ-GEN-01",
                required_dataset_role="CALIBRATION_CV",
                min_sample_or_events=100,
                required_modalities=["clinical"],
                required_capability_gates=[],
                notes="Evaluated strictly on discovery CV; consumed external holdouts remain locked.",
            )
        ]

    hyp = _assemble_hypothesis(
        question=q,
        title=title,
        statement=statement,
        mechanism_text=mechanism,
        predictions=preds,
        falsification_criteria=crits,
        required_evidence=req_ev,
        distinguishing_novelty_note=distinguishing_novelty_note,
        retriever=retriever,
        ledger=ledger,
        memory_records=memory_records,
    )
    return q, hyp


def generate_hypothesis_from_residual(
    residual_name: str,
    observed_residual_summary: str,
    *,
    artifact_id: str = "ATHENA::ablation_benchmark_report",
    retriever: HybridEvidenceRetriever | None = None,
    ledger: VersionedEvidenceLedger | None = None,
    memory_records: list[ScientificMemoryRecord] | None = None,
) -> tuple[ResearchQuestion, ScientificHypothesis]:
    """Generate a hypothesis explaining an unexplained model residual (P5-109)."""
    prompt = f"Explain unexplained model residual '{residual_name}': {observed_residual_summary}"
    q = ResearchQuestion(
        question_id=_short_id("RQ-RES", f"{residual_name}:{observed_residual_summary}"),
        prompt=prompt,
        biological_scope="LUAD",
        trigger_source="model_residual",
        trigger_artifact_ids=[artifact_id],
        created_at_utc=_utc_now(),
    )
    hyp = _assemble_hypothesis(
        question=q,
        title=f"Residual Decomposition: {residual_name}",
        statement=(
            f"The residual '{residual_name}' ({observed_residual_summary}) is explained by subgroup-specific "
            f"biological/pathway heterogeneity rather than stage-invariant linear hazard proportionality."
        ),
        mechanism_text=(
            f"Within high-residual LUAD strata ({residual_name}), pathway activation (KEAP1/NRF2_Oxidative_Stress, "
            f"PI3K_AKT_mTOR, TP53) shifts hazard dynamics relative to clinical stage alone."
        ),
        predictions=[
            PredictedObservation(
                prediction_id="PRED-RES-01",
                observable=f"Within-stratum discrimination / calibration residual reduction for {residual_name}",
                expected_direction="decrease",
                metric_name="residual_ibs_reduction",
                expected_effect_size=">= 0.01 IBS reduction in target residual stratum",
                cohort_or_context="Discovery CV subgroup analysis",
                distinguishes_from_alternatives="Null permutation of molecular covariates isolates genuine signal from regularization.",
            )
        ],
        falsification_criteria=[
            FalsificationCriterion(
                criterion_id="CRIT-RES-01",
                metric_name="residual_ibs_reduction",
                comparator="ge",
                threshold=0.01,
                p_value_max=0.05,
                description="Paired IBS reduction in residual stratum >= 0.01 (p <= 0.05).",
            )
        ],
        required_evidence=[
            RequiredEvidence(
                requirement_id="REQ-RES-01",
                required_dataset_role="CALIBRATION_CV",
                min_sample_or_events=50,
                required_modalities=["clinical", "rna_expression"],
                required_capability_gates=[],
            )
        ],
        distinguishing_novelty_note=(
            f"Targets specific empirical residual '{residual_name}' with within-stratum null-permutation control."
        ),
        retriever=retriever,
        ledger=ledger,
        memory_records=memory_records,
    )
    return q, hyp


def generate_hypothesis_from_conflict(
    conflict: EvidenceConflict,
    *,
    retriever: HybridEvidenceRetriever | None = None,
    ledger: VersionedEvidenceLedger | None = None,
    memory_records: list[ScientificMemoryRecord] | None = None,
) -> tuple[ResearchQuestion, ScientificHypothesis]:
    """Generate a distinguishing hypothesis directly from a P5.0 EvidenceConflict (P5-110)."""
    prompt = f"Resolve evidence conflict {conflict.conflict_id} ({conflict.conflict_type}): {conflict.description}"
    q = ResearchQuestion(
        question_id=_short_id("RQ-CONF", conflict.conflict_id),
        prompt=prompt,
        biological_scope="LUAD",
        trigger_source="evidence_conflict",
        trigger_artifact_ids=list(conflict.evidence_record_ids),
        created_at_utc=_utc_now(),
    )
    hint = conflict.distinguishing_experiment_hint or "Run controlled paired ablation across conflicting methods/cohorts."
    hyp = _assemble_hypothesis(
        question=q,
        title=f"Conflict Resolution Hypothesis for {conflict.conflict_id}",
        statement=(
            f"Conflict '{conflict.conflict_id}' ({conflict.conflict_type}) arises from a measurable methodological "
            f"or biological moderator; testing '{hint}' resolves the discrepancy."
        ),
        mechanism_text=(
            f"Divergence between {conflict.claim_a_id} and {conflict.claim_b_id} is driven by {conflict.conflict_type}: "
            f"{conflict.description}"
        ),
        predictions=[
            PredictedObservation(
                prediction_id="PRED-CONF-01",
                observable=f"Concordance metric after controlled stratification for {conflict.conflict_id}",
                expected_direction="increase",
                metric_name="conflict_resolution_concordance",
                expected_effect_size=">= +0.20 concordance gain or CI overlap restored",
                cohort_or_context="Controlled paired diagnostic on conflict source records",
                distinguishes_from_alternatives="Directly tests whether conflict is methodological artifact vs true biological heterogeneity.",
            )
        ],
        falsification_criteria=[
            FalsificationCriterion(
                criterion_id="CRIT-CONF-01",
                metric_name="conflict_resolution_concordance",
                comparator="ge",
                threshold=0.20,
                p_value_max=0.05,
                description="Controlled stratification improves cross-method/cross-cohort concordance by >= 0.20.",
            )
        ],
        required_evidence=[
            RequiredEvidence(
                requirement_id="REQ-CONF-01",
                required_dataset_role="CALIBRATION_CV",
                min_sample_or_events=60,
                required_modalities=["clinical", "rna_expression"],
                required_capability_gates=[],
                notes=f"Distinguishing experiment hint: {hint}",
            )
        ],
        distinguishing_novelty_note=(
            f"Specifically designed to adjudicate open P5.0 conflict {conflict.conflict_id} via: {hint}"
        ),
        retriever=retriever,
        ledger=ledger,
        memory_records=memory_records,
    )
    return q, hyp


def generate_hypothesis_from_failed_experiment(
    failed_hypothesis_id: str,
    *,
    new_distinguishing_mechanism: str,
    retriever: HybridEvidenceRetriever | None = None,
    ledger: VersionedEvidenceLedger | None = None,
    memory_records: list[ScientificMemoryRecord] | None = None,
    hypotheses_dir: Path | None = None,
) -> tuple[ResearchQuestion, ScientificHypothesis]:
    """Generate a successor hypothesis from a prior FAILED experiment, blocking near-duplicates without novelty (P5-111)."""
    registry = load_hypothesis_registry(hypotheses_dir)
    prior = registry.get(failed_hypothesis_id)
    prior_stmt = prior.statement if prior is not None else f"Prior failed hypothesis {failed_hypothesis_id}"
    prior_title = prior.title if prior is not None else failed_hypothesis_id

    prompt = (
        f"Address failure of {failed_hypothesis_id} ({prior_title}) using new mechanism: "
        f"{new_distinguishing_mechanism}"
    )
    q = ResearchQuestion(
        question_id=_short_id("RQ-FAIL", f"{failed_hypothesis_id}:{new_distinguishing_mechanism}"),
        prompt=prompt,
        biological_scope="LUAD",
        trigger_source="failed_experiment",
        parent_hypothesis_ids=[failed_hypothesis_id],
        created_at_utc=_utc_now(),
    )
    statement = (
        f"To overcome the failure of {failed_hypothesis_id} ({prior_stmt[:120]}), "
        f"{new_distinguishing_mechanism.strip() or prior_stmt}"
    )
    hyp = _assemble_hypothesis(
        question=q,
        title=f"Post-Failure Diagnostic Successor to {failed_hypothesis_id}",
        statement=statement,
        mechanism_text=new_distinguishing_mechanism or prior_stmt,
        predictions=[
            PredictedObservation(
                prediction_id="PRED-FAIL-01",
                observable=f"Primary failure bottleneck of {failed_hypothesis_id} resolved under new mechanism",
                expected_direction="increase",
                metric_name="delta_over_prior_failed_baseline",
                expected_effect_size="Strictly positive paired improvement meeting pre-registered margin",
                cohort_or_context="Fresh non-consumed evaluation partition",
                distinguishes_from_alternatives=f"Explicitly isolates failure mode of {failed_hypothesis_id} rather than scaling the same recipe.",
            )
        ],
        falsification_criteria=[
            FalsificationCriterion(
                criterion_id="CRIT-FAIL-01",
                metric_name="delta_over_prior_failed_baseline",
                comparator="gt",
                threshold=0.03,
                p_value_max=0.05,
                description=f"Must strictly outperform {failed_hypothesis_id} by > +0.03 (p <= 0.05) on non-consumed data.",
            )
        ],
        required_evidence=[
            RequiredEvidence(
                requirement_id="REQ-FAIL-01",
                required_dataset_role="UNTOUCHED_EXTERNAL_HOLDOUT",
                min_sample_or_events=50,
                required_modalities=["clinical"],
                required_capability_gates=[],
                notes=f"Cannot reuse consumed splits from {failed_hypothesis_id}.",
            )
        ],
        distinguishing_novelty_note=new_distinguishing_mechanism.strip(),
        retriever=retriever,
        ledger=ledger,
        memory_records=memory_records,
    )
    return q, hyp
