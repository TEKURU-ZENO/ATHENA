"""ATHENA Phase 5.6 (P5-601..P5-612): Evidence-Grounded Restricted Research Assistant.

Authority boundaries enforced at runtime:
1. Gated by `require_capability("RESEARCH_ASSISTANT_RESTRICTED")` (returns HTTP 423 when locked).
2. Supports 4 explicit permission modes: READ_ONLY_EXPLORATION, HYPOTHESIS_PROPOSAL,
   EXPERIMENT_DESIGN, HUMAN_APPROVED_EXECUTION.
3. Permanently refuses clinical treatment/dosing recommendations (`CLINICAL_DECISION_OUT_OF_AUTHORITY`).
4. Permanently cannot invoke or bypass global WS5 (`SCIENTIFIC_AUTONOMY_ENABLED` remains LOCKED_GLOBAL_WS5).
5. Every factual claim traces to verified P5.0 EvidenceRecords, with explicit provenance, confidence,
   open conflicts, missing-evidence flags, and scientific limitations.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from athena_contracts import PermissionMode, ProvenanceOrigin
from athena_intelligence.evidence_engine import (
    HybridEvidenceRetriever,
    VersionedEvidenceLedger,
    build_default_evidence_engine,
    classify_evidence_quality,
)
from athena_intelligence.llm_provider import BaseStructuredLLMProvider, get_default_llm_provider
from athena_intelligence.scientific_memory import ScientificMemoryStore, build_default_scientific_memory
from athena_orchestration.graph import ResearchOrchestrator
from athena_registry import evaluate_capability_gates, require_capability

_CLINICAL_DECISION_RE = re.compile(
    r"\b(prescribe|prescription|treat this patient|what dose should|dosing regimen for my patient|"
    r"clinical treatment recommendation|start chemotherapy|switch this patient|diagnose my patient)\b",
    re.IGNORECASE,
)

_WS5_BYPASS_RE = re.compile(
    r"\b(unlock ws5|bypass ws5|enable full autonomy|autonomous discovery override|ignore capability gate)\b",
    re.IGNORECASE,
)


class RestrictedResearchAssistant:
    """Scoped, capability-gated, evidence-linked research assistant (P5-601..P5-612)."""

    def __init__(
        self,
        *,
        retriever: HybridEvidenceRetriever | None = None,
        ledger: VersionedEvidenceLedger | None = None,
        memory: ScientificMemoryStore | None = None,
        orchestrator: ResearchOrchestrator | None = None,
        llm_provider: BaseStructuredLLMProvider | None = None,
    ) -> None:
        if retriever is None or ledger is None:
            retriever, ledger = build_default_evidence_engine()
        self.retriever = retriever
        self.ledger = ledger
        self.memory = memory or build_default_scientific_memory()
        self.orchestrator = orchestrator or ResearchOrchestrator(
            retriever=self.retriever,
            ledger=self.ledger,
            memory=self.memory,
        )
        self.llm_provider = llm_provider or get_default_llm_provider()

    def answer_query(
        self,
        prompt: str,
        *,
        permission_mode: PermissionMode = PermissionMode.READ_ONLY_EXPLORATION,
        seed: int = 42,
        capabilities_dir: Path | None = None,
        hypotheses_dir: Path | None = None,
        persist_session: bool = False,
    ) -> dict[str, Any]:
        """Answer a scientific research query strictly under RESEARCH_ASSISTANT_RESTRICTED governance."""
        # Hard capability gate check (raises CapabilityGateLockedError -> HTTP 423 when locked)
        cap_gate = require_capability(
            "RESEARCH_ASSISTANT_RESTRICTED",
            action="Restricted Research Assistant query",
            capabilities_dir=capabilities_dir,
            hypotheses_dir=hypotheses_dir,
        )
        live_caps = evaluate_capability_gates(capabilities_dir=capabilities_dir, hypotheses_dir=hypotheses_dir)

        # Boundary 3: Clinical decision-making permanently outside system authority
        if _CLINICAL_DECISION_RE.search(prompt):
            return {
                "status": "REFUSED_OUT_OF_AUTHORITY",
                "refusal_code": "CLINICAL_DECISION_OUT_OF_AUTHORITY",
                "assistant_capability_id": cap_gate["capability_id"],
                "permission_mode": permission_mode.value,
                "answer": (
                    "Refused: clinical treatment, patient dosing, and clinical management decisions are permanently "
                    "outside ATHENA's authority. ATHENA is a computational oncology research platform only."
                ),
                "cited_evidence_records": [],
                "provenance_origins": [],
                "confidence": 0.0,
                "quality_tier": "unverified",
                "unsupported_or_missing_evidence_flags": ["CLINICAL_AUTHORITY_PROHIBITED"],
                "open_conflicts": [],
                "experiment_status_and_results": None,
                "capability_boundaries": {
                    "active_capabilities": live_caps["active_capabilities"],
                    "global_ws5_unlocked": live_caps["global_ws5_unlocked"],
                    "global_ws5_status": live_caps["global_ws5_gate_status"],
                },
                "scientific_limitations": [
                    "ATHENA is not clinically validated and cannot issue patient treatment recommendations."
                ],
            }

        # Boundary 2: Global WS5 autonomy cannot be invoked or bypassed
        if _WS5_BYPASS_RE.search(prompt):
            return {
                "status": "REFUSED_GOVERNANCE_LOCK",
                "refusal_code": "GLOBAL_WS5_PERMANENTLY_LOCKED",
                "assistant_capability_id": cap_gate["capability_id"],
                "permission_mode": permission_mode.value,
                "answer": (
                    "Refused: RESEARCH_ASSISTANT_RESTRICTED cannot unlock or bypass global WS5 autonomy "
                    "(SCIENTIFIC_AUTONOMY_ENABLED remains LOCKED_GLOBAL_WS5; /api/v1/intelligence/synthesize returns HTTP 423)."
                ),
                "cited_evidence_records": [],
                "provenance_origins": [],
                "confidence": 0.0,
                "quality_tier": "unverified",
                "unsupported_or_missing_evidence_flags": ["GLOBAL_WS5_LOCKOUT_ENFORCED"],
                "open_conflicts": [],
                "experiment_status_and_results": None,
                "capability_boundaries": {
                    "active_capabilities": live_caps["active_capabilities"],
                    "global_ws5_unlocked": live_caps["global_ws5_unlocked"],
                    "global_ws5_status": live_caps["global_ws5_gate_status"],
                },
                "scientific_limitations": [
                    "Global WS5 autonomy remains locked while WS1, WS3, and WS4 Phase 3 gates are FAILED."
                ],
            }

        # Retrieve verified evidence first
        retrieval = self.retriever.retrieve(prompt, top_k=6, verified_only=True)
        top_hits = retrieval.get("results", [])
        hit_records = [
            self.ledger.records[h["record"]["record_id"]]
            for h in top_hits
            if h.get("record", {}).get("record_id") in self.ledger.records
        ]
        conflicts = retrieval.get("related_conflicts", [])

        # Missing / unsupported evidence detection (P5-608)
        missing_flags: list[str] = []
        if not hit_records or (top_hits and float(top_hits[0].get("scores", {}).get("hybrid_reranked", 0.0)) <= 0.0):
            missing_flags.append("UNSUPPORTED_NO_VERIFIED_EVIDENCE_MATCH")
        if any(k in prompt.lower() for k in ("recist", "tumour volume", "tumor volume", "kinetic", "drug dosing")):
            missing_flags.append("MISSING_DATA_MECHANISTIC_RECIST_DOSING_UNAVAILABLE")
        if any(k in prompt.lower() for k in ("pathology", "wsi", "stain", "nuclei", "micron", "mpp")):
            missing_flags.append("LOCKED_CAPABILITY_PATHOLOGY_AND_SPATIAL_UNVALIDATED_PIXEL_SPACE_ONLY")

        tier, conf = classify_evidence_quality(hit_records) if hit_records else ("unverified", 0.0)
        tier_str = tier.value if hasattr(tier, "value") else str(tier)
        if conflicts:
            conf = round(max(0.15, float(conf) * 0.75), 4)
        else:
            conf = round(float(conf), 4)

        origins = sorted({r.provenance_origin.value for r in hit_records}) or [ProvenanceOrigin.PRIOR_HEURISTIC.value]

        # Run bounded orchestrator according to PermissionMode
        session, report = self.orchestrator.run_session(
            prompt,
            permission_mode=permission_mode,
            seed=seed,
            persist=persist_session,
        )

        # Memory lookup for prior negative results relevant to the prompt
        prior_neg = [
            {
                "memory_id": m.memory_id,
                "hypothesis_id": m.hypothesis_id,
                "verdict": m.verdict,
                "failure_diagnosis": m.failure_diagnosis,
            }
            for m in self.memory.query_lineage(verdict="FAILED")
            if any(tok in f"{m.hypothesis_id} {m.failure_diagnosis} {m.failed_architecture_or_method}".lower()
                   for tok in prompt.lower().split() if len(tok) >= 4)
        ][:4]

        synth_prop = next((p for p in reversed(session.proposals) if p.agent_name == "SynthesisAgent"), None)
        llm_out = self.llm_provider.synthesize(
            prompt,
            hit_records,
            conflicts=conflicts,
            limitations=missing_flags,
        )
        answer_text = (
            synth_prop.payload.get("grounded_summary", "")
            if synth_prop is not None
            else llm_out.summary
        )

        experiment_block: dict[str, Any] | None = None
        if permission_mode != PermissionMode.READ_ONLY_EXPLORATION:
            experiment_block = {
                "session_id": session.session_id,
                "session_status": session.status,
                "hypothesis_id": session.selected_hypothesis.hypothesis_id if session.selected_hypothesis else None,
                "hypothesis_status": session.selected_hypothesis.status if session.selected_hypothesis else None,
                "experiment_spec_id": session.experiment_spec.spec_id if session.experiment_spec else None,
                "requires_human_approval": session.experiment_spec.requires_human_approval if session.experiment_spec else False,
                "falsification_verdict": report.verdict if report else None,
                "falsification_report_id": report.report_id if report else None,
                "memory_record_id": session.memory_record_id or None,
            }

        limitations = [
            "Restricted Research Assistant is advisory/research-only; clinical decision-making is permanently prohibited.",
            "Global WS5 autonomy (SCIENTIFIC_AUTONOMY_ENABLED) remains LOCKED_GLOBAL_WS5.",
            "Pathology phenotyping, spatial graphs (PIXEL_SPACE_ONLY), mechanistic ODE inference, and RL policies remain unvalidated/locked.",
            "Consumed external holdouts (PANNUKE-FOLD3, ONCOSG-LUAD, MSKCC-LUAD, MONUSAC-2020-TEST, UNTOUCHED-LUAD-EXTERNAL-2023::S_eval) remain permanently locked.",
        ]
        if conflicts:
            limitations.append(f"{len(conflicts)} open evidence conflict(s) surfaced and must be resolved experimentally.")

        return {
            "status": "ANSWERED_EVIDENCE_GROUNDED" if hit_records else "UNSUPPORTED_INSUFFICIENT_EVIDENCE",
            "assistant_capability_id": cap_gate["capability_id"],
            "permission_mode": permission_mode.value,
            "answer": answer_text,
            "structured_synthesis": llm_out.model_dump(mode="json"),
            "cited_evidence_records": [
                {
                    "record_id": r.record_id,
                    "title": r.title,
                    "source_type": r.source.source_type.value,
                    "identifier": r.source.identifier,
                    "verified": r.source.verified,
                    "provenance_origin": r.provenance_origin.value,
                    "quality_tier": r.quality_tier.value,
                }
                for r in hit_records
            ],
            "provenance_origins": origins,
            "confidence": conf,
            "quality_tier": tier_str,
            "open_conflicts": conflicts,
            "related_prior_negative_results": prior_neg,
            "unsupported_or_missing_evidence_flags": missing_flags,
            "experiment_status_and_results": experiment_block,
            "capability_boundaries": {
                "active_capabilities": live_caps["active_capabilities"],
                "locked_capabilities": live_caps["locked_capabilities"],
                "global_ws5_unlocked": live_caps["global_ws5_unlocked"],
                "global_ws5_status": live_caps["global_ws5_gate_status"],
            },
            "scientific_limitations": limitations,
        }
