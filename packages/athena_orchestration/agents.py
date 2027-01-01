"""ATHENA Phase 5.3 Twelve Bounded Specialist Agents (P5-301, P5-303, P5-306, P5-307).

Every specialist agent:
1. Consumes read-only shared scientific context.
2. Checks its manifest permissions before executing tools.
3. Emits a typed `AgentProposal` ONLY — never directly mutates registries, manifests, or verdicts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from athena_contracts import (
    AgentProposal,
    ExperimentSpecification,
    FalsificationReport,
    PermissionMode,
    ProvenanceOrigin,
    ResearchQuestion,
    ScientificHypothesis,
)
from athena_intelligence.evidence_engine import (
    HybridEvidenceRetriever,
    VersionedEvidenceLedger,
)
from athena_intelligence.experiment_designer import (
    CONSUMED_TEST_SPLITS,
    design_experiment_specification,
)
from athena_intelligence.hypothesis_engine import (
    generate_hypothesis_from_conflict,
    generate_hypothesis_from_question,
    validate_hypothesis_for_registration,
)
from athena_intelligence.scientific_memory import ScientificMemoryStore
from athena_orchestration.permissions import assert_agent_permission
from athena_registry import evaluate_capability_gates


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _prop_id(agent_name: str, salt: str) -> str:
    return f"PROP-{agent_name[:6].upper()}-{hashlib.sha256(salt.encode('utf-8')).hexdigest()[:8].upper()}"


@dataclass(frozen=True)
class SharedResearchContext:
    """Immutable read-only context passed to every specialist agent (P5-307)."""

    session_id: str
    question: ResearchQuestion
    permission_mode: PermissionMode
    retriever: HybridEvidenceRetriever
    ledger: VersionedEvidenceLedger
    memory: ScientificMemoryStore
    capability_report: dict[str, Any]
    seed: int = 42


class BaseSpecialistAgent:
    agent_name: str = "BaseAgent"
    proposal_type: str = "GenericProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        raise NotImplementedError


class EvidenceAgent(BaseSpecialistAgent):
    agent_name = "EvidenceAgent"
    proposal_type = "EvidenceLedgerProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="hybrid_retrieval")
        res = ctx.retriever.retrieve(ctx.question.prompt, top_k=8, verified_only=True)
        record_ids = [item["record"]["record_id"] for item in res.get("results", [])]
        conflict_ids = [c["conflict_id"] for c in res.get("related_conflicts", [])]
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:{ctx.question.prompt}"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "record_ids": record_ids,
                "conflict_ids": conflict_ids,
                "top_results": res.get("results", [])[:5],
                "related_conflicts": res.get("related_conflicts", []),
            },
            supporting_evidence_ids=record_ids,
            provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL, ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


class BiologyAgent(BaseSpecialistAgent):
    agent_name = "BiologyAgent"
    proposal_type = "BiologicalContextProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="kg_structured_retrieve")
        hits = ctx.retriever.kg.structured_retrieve(query=ctx.question.prompt)[:6]
        matched = [item["edge"] for item in hits]
        ev_ids = [f"KG::{e['source_id']}->{e['relation_type']}->{e['target_id']}" for e in matched]
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:bio"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "matched_kg_edges": matched,
                "biological_invariant": "Somatic mutation presence is strictly distinct from inferred pathway activity.",
            },
            supporting_evidence_ids=ev_ids,
            capability_warnings=["Molecular pathway agreement carries an open PI3K_AKT_mTOR method discrepancy (r=-0.255)."],
            provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL, ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


class PathologyAgent(BaseSpecialistAgent):
    agent_name = "PathologyAgent"
    proposal_type = "PathologyAssessmentProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="capability_gate_check")
        caps = ctx.capability_report["capabilities"]
        pheno_st = caps["PATHOLOGY_PHENOTYPING_VALIDATED"]["status"]
        spat_st = caps["SPATIAL_REPRESENTATION_VALIDATED"]["status"]
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:path"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "pathology_phenotyping_status": pheno_st,
                "spatial_representation_status": spat_st,
                "mpp_policy": "PIXEL_SPACE_ONLY",
                "guidance": "Do not claim validated histopathological phenotyping or micrometer spatial features.",
            },
            supporting_evidence_ids=["ATHENA::p4_h1_1_report", "ATHENA::p4_h1_2_slidegraph_report"],
            capability_warnings=[
                f"PATHOLOGY_PHENOTYPING_VALIDATED={pheno_st}",
                f"SPATIAL_REPRESENTATION_VALIDATED={spat_st}",
                "PIXEL_SPACE_ONLY: native slide MPP unverified.",
            ],
            provenance_origins=[ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


class LongitudinalAgent(BaseSpecialistAgent):
    agent_name = "LongitudinalAgent"
    proposal_type = "TemporalAnalysisProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="capability_gate_check")
        cap = ctx.capability_report["capabilities"]["LONGITUDINAL_STATE_FORECAST_VALIDATED"]
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:long"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "active_baseline": "H2.3 homogeneous categorical CTMC",
                "capability_status": cap["status"],
                "scope_limit": "Categorical clinical response states only (CR/PR/SD/PD); never kinetic tumour-growth inference.",
            },
            supporting_evidence_ids=["ATHENA::p4_h4_1_twin_verification", "ATHENA::p4_h2_1_longitudinal_report"],
            capability_warnings=["Forbidden from kinetic tumour-growth or drug-response dosing inference."],
            provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL, ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


class MechanisticAgent(BaseSpecialistAgent):
    agent_name = "MechanisticAgent"
    proposal_type = "IdentifiabilityAssessment"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="capability_gate_check")
        cap = ctx.capability_report["capabilities"]["MECHANISTIC_INFERENCE_VALIDATED"]
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:mech"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "mechanistic_capability_status": cap["status"],
                "failure_class": cap["failure_class"],
                "identifiability_summary": "7-param ODE rank=2/7 (FIM cond ~8.22e24); 0/6 public TCIA lung collections link RECIST + dosing.",
            },
            supporting_evidence_ids=["ATHENA::p4_h2_2_reduced_ode_identifiability", "ATHENA::p4_longitudinal_cohort_feasibility"],
            capability_warnings=[
                f"MECHANISTIC_INFERENCE_VALIDATED={cap['status']} (missing empirical longitudinal RECIST+dosing data)."
            ],
            provenance_origins=[ProvenanceOrigin.PRIOR_HEURISTIC, ProvenanceOrigin.SIMULATED_MECHANISTIC],
            created_at_utc=_utc_now(),
        )


class HypothesisAgent(BaseSpecialistAgent):
    agent_name = "HypothesisAgent"
    proposal_type = "ScientificHypothesisProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="hypothesis_generator")
        conflict = kwargs.get("conflict")
        novelty_note = kwargs.get("distinguishing_novelty_note", "")
        if conflict is not None:
            _, hyp = generate_hypothesis_from_conflict(
                conflict,
                retriever=ctx.retriever,
                ledger=ctx.ledger,
                memory_records=ctx.memory.records,
            )
        else:
            _, hyp = generate_hypothesis_from_question(
                ctx.question.prompt,
                biological_scope=ctx.question.biological_scope,
                distinguishing_novelty_note=novelty_note,
                retriever=ctx.retriever,
                ledger=ctx.ledger,
                memory_records=ctx.memory.records,
            )
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:{hyp.hypothesis_id}"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={"hypothesis": hyp.model_dump(mode="json")},
            supporting_evidence_ids=list(hyp.primary_mechanism.supporting_evidence_ids),
            capability_warnings=list(hyp.registration_blocked_reasons),
            provenance_origins=list(hyp.provenance_origins),
            created_at_utc=_utc_now(),
        )


class DataAuditorAgent(BaseSpecialistAgent):
    agent_name = "DataAuditorAgent"
    proposal_type = "DatasetEligibilityReport"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="consumed_split_check")
        spec: ExperimentSpecification | None = kwargs.get("spec")
        locked = sorted(CONSUMED_TEST_SPLITS.keys())
        violations = []
        if spec is not None:
            for d in spec.eligible_datasets:
                if not d.eligible:
                    violations.extend(d.rejection_reasons)
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:audit"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "consumed_splits_enforced": locked,
                "violations": violations,
                "audit_passed": len(violations) == 0,
            },
            supporting_evidence_ids=["MANIFEST::raw_data_manifest"],
            capability_warnings=violations,
            provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL],
            created_at_utc=_utc_now(),
        )


class ExperimentDesignerAgent(BaseSpecialistAgent):
    agent_name = "ExperimentDesignerAgent"
    proposal_type = "ExperimentSpecificationProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="experiment_spec_builder")
        hyp: ScientificHypothesis = kwargs["hypothesis"]
        runner_id = kwargs.get("runner_id")
        if runner_id is None:
            low = ctx.question.prompt.lower()
            if any(k in low for k in ("longitudinal", "ctmc", "response", "timeline")):
                runner_id = "longitudinal_ctmc_calibration_check"
            elif any(k in low for k in ("survival", "c-index", "stage", "omics")):
                runner_id = "survival_clinical_vs_omics_bootstrap"
            else:
                runner_id = "molecular_pathway_disagreement_audit"

        spec = design_experiment_specification(
            hyp,
            dataset_requests=kwargs.get("dataset_requests"),
            runner_id=runner_id,
            seed=ctx.seed,
            requires_gpu=bool(kwargs.get("requires_gpu", False)),
            max_wall_sec=int(kwargs.get("max_wall_sec", 120)),
        )
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:{spec.spec_id}"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={"experiment_spec": spec.model_dump(mode="json")},
            supporting_evidence_ids=list(hyp.primary_mechanism.supporting_evidence_ids),
            capability_warnings=list(spec.blocking_reasons) + list(spec.human_approval_reasons),
            provenance_origins=list(hyp.provenance_origins),
            created_at_utc=_utc_now(),
        )


class ExecutionAgent(BaseSpecialistAgent):
    agent_name = "ExecutionAgent"
    proposal_type = "ExecutionReceiptProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="sandboxed_deterministic_runner")
        spec: ExperimentSpecification = kwargs["spec"]
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:{spec.spec_id}"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "ready_to_execute": spec.preregistration_valid,
                "spec_id": spec.spec_id,
                "runner_id": spec.protocol.runner_id,
                "config_sha256": spec.config_sha256,
            },
            supporting_evidence_ids=[],
            capability_warnings=list(spec.blocking_reasons),
            provenance_origins=[ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


class StatisticalCriticAgent(BaseSpecialistAgent):
    agent_name = "StatisticalCriticAgent"
    proposal_type = "StatisticalCritiqueProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="protocol_deviation_check")
        spec: ExperimentSpecification | None = kwargs.get("spec")
        report: FalsificationReport | None = kwargs.get("report")
        issues: list[str] = []
        if spec is not None and spec.statistical_plan.achieved_power_estimate < 0.70:
            issues.append(f"UNDERPOWERED: achieved power {spec.statistical_plan.achieved_power_estimate:.2f} < 0.70.")
        if report is not None:
            if not report.confirmatory_valid:
                issues.append("PROTOCOL_DEVIATION: confirmatory validity invalidated.")
            if report.verdict == "FAILED":
                issues.append("PRE_REGISTERED_THRESHOLDS_NOT_MET: threshold loosening strictly prohibited.")
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:statcritic"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "statistical_issues": issues,
                "approved_statistically": len(issues) == 0,
            },
            supporting_evidence_ids=[],
            capability_warnings=issues,
            provenance_origins=[ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


class ScientificCriticAgent(BaseSpecialistAgent):
    agent_name = "ScientificCriticAgent"
    proposal_type = "FalsificationCritiqueProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="falsification_audit")
        hyp: ScientificHypothesis | None = kwargs.get("hypothesis")
        report: FalsificationReport | None = kwargs.get("report")
        critiques: list[str] = []
        if hyp is not None:
            ok, reasons = validate_hypothesis_for_registration(hyp)
            if not ok:
                critiques.extend(reasons)
        prior_failed = ctx.memory.query_lineage(verdict="FAILED")
        if report is not None and report.verdict != "PASSED":
            critiques.append(f"Verdict={report.verdict}; retain negative/inconclusive result in ScientificMemoryStore.")
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:scicritic"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "critiques": critiques,
                "prior_failed_records_checked": len(prior_failed),
                "exploratory_separated": True if report is None else bool(report.scientific_review_required),
            },
            supporting_evidence_ids=list(hyp.primary_mechanism.supporting_evidence_ids) if hyp else [],
            capability_warnings=critiques,
            provenance_origins=[ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


class SynthesisAgent(BaseSpecialistAgent):
    agent_name = "SynthesisAgent"
    proposal_type = "EvidenceGroundedReportProposal"

    def run(self, ctx: SharedResearchContext, **kwargs: Any) -> AgentProposal:
        assert_agent_permission(self.agent_name, permission_mode=ctx.permission_mode, tool_name="report_citation_assembler")
        evidence_ids: list[str] = list(kwargs.get("evidence_ids", []))
        report: FalsificationReport | None = kwargs.get("report")
        hyp: ScientificHypothesis | None = kwargs.get("hypothesis")
        summary_lines = [
            f"Question: {ctx.question.prompt}",
            f"Verified evidence records cited: {len(evidence_ids)} ({', '.join(evidence_ids[:5])}).",
        ]
        if hyp is not None:
            summary_lines.append(f"Hypothesis {hyp.hypothesis_id}: {hyp.statement} [status={hyp.status}].")
        if report is not None:
            summary_lines.append(
                f"Falsification verdict: {report.verdict} (confirmatory_valid={report.confirmatory_valid}, "
                f"review={report.scientific_review_status})."
            )
        summary_lines.append(
            f"Active capabilities: {ctx.capability_report['active_capabilities']}; "
            f"Global WS5 unlocked: {ctx.capability_report['global_ws5_unlocked']}."
        )
        return AgentProposal(
            proposal_id=_prop_id(self.agent_name, f"{ctx.session_id}:synth"),
            agent_name=self.agent_name,
            proposal_type=self.proposal_type,
            payload={
                "grounded_summary": " ".join(summary_lines),
                "cited_evidence_ids": evidence_ids,
                "global_ws5_unlocked": ctx.capability_report["global_ws5_unlocked"],
            },
            supporting_evidence_ids=evidence_ids,
            capability_warnings=[
                "Advisory/research synthesis only; global WS5 autonomy remains locked and clinical decisions are prohibited."
            ],
            provenance_origins=[ProvenanceOrigin.OBSERVED_EXTERNAL, ProvenanceOrigin.DERIVED_FROM_OBSERVED],
            created_at_utc=_utc_now(),
        )


ALL_SPECIALIST_AGENTS: dict[str, BaseSpecialistAgent] = {
    a.agent_name: a
    for a in (
        EvidenceAgent(),
        DataAuditorAgent(),
        BiologyAgent(),
        PathologyAgent(),
        LongitudinalAgent(),
        MechanisticAgent(),
        HypothesisAgent(),
        ExperimentDesignerAgent(),
        ExecutionAgent(),
        StatisticalCriticAgent(),
        ScientificCriticAgent(),
        SynthesisAgent(),
    )
}
