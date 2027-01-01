"""ATHENA Phase 5.3 LangGraph Multi-Agent Research Orchestrator (P5-301..P5-315).

Implements:
- Deterministic StateGraph workflow (uses real `langgraph.graph.StateGraph` when installed, with
  identical deterministic sequential fallback in minimal environments).
- Specialist routing across all 12 bounded agents emitting typed `AgentProposal` objects.
- Disagreement resolution (`resolve_agent_disagreements`) failing conservative and logging dissent.
- Human approval interrupts (`AWAITING_HUMAN_APPROVAL`) + `approve_research_session(...)`.
- Immutable `AgentExecutionReceipt` persistence and deterministic `replay_research_session(...)`.
- Agent-level evaluation benchmark (`run_agent_benchmarks`).
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from athena_contracts import (
    AgentExecutionReceipt,
    ExperimentSpecification,
    FalsificationReport,
    HumanApprovalRecord,
    PermissionMode,
    ResearchQuestion,
    ResearchSessionState,
    ScientificHypothesis,
)
from athena_intelligence.evidence_engine import (
    HybridEvidenceRetriever,
    VersionedEvidenceLedger,
    build_default_evidence_engine,
)
from athena_intelligence.experiment_designer import preregister_experiment_spec
from athena_intelligence.falsification_engine import execute_and_falsify
from athena_intelligence.scientific_memory import ScientificMemoryStore, build_default_scientific_memory
from athena_orchestration.agents import ALL_SPECIALIST_AGENTS, SharedResearchContext
from athena_orchestration.permissions import (
    assert_agent_permission,
    check_session_budget,
)
from athena_registry import evaluate_capability_gates

ROOT = Path(__file__).resolve().parents[2]
SESSIONS_DIR = ROOT / "artifacts" / "experiments" / "sessions"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def resolve_agent_disagreements(session: ResearchSessionState) -> list[dict[str, Any]]:
    """Detect and conservatively resolve disagreements between proposer and critic agents (P5-309)."""
    disagreements: list[dict[str, Any]] = []
    by_agent = {p.agent_name: p for p in session.proposals}

    hyp_prop = by_agent.get("HypothesisAgent")
    sci_prop = by_agent.get("ScientificCriticAgent")
    stat_prop = by_agent.get("StatisticalCriticAgent")
    audit_prop = by_agent.get("DataAuditorAgent")

    if hyp_prop and sci_prop and sci_prop.payload.get("critiques"):
        disagreements.append(
            {
                "agents": ["HypothesisAgent", "ScientificCriticAgent"],
                "topic": "hypothesis_or_verdict_validity",
                "dissent": sci_prop.payload["critiques"],
                "resolution": "CONSERVATIVE_CRITIC_PRECEDENCE",
            }
        )
    if stat_prop and not stat_prop.payload.get("approved_statistically", True):
        disagreements.append(
            {
                "agents": ["ExperimentDesignerAgent", "StatisticalCriticAgent"],
                "topic": "statistical_power_or_protocol",
                "dissent": stat_prop.payload.get("statistical_issues", []),
                "resolution": "CONSERVATIVE_CRITIC_PRECEDENCE",
            }
        )
    if audit_prop and not audit_prop.payload.get("audit_passed", True):
        disagreements.append(
            {
                "agents": ["ExperimentDesignerAgent", "DataAuditorAgent"],
                "topic": "dataset_eligibility_or_consumed_split",
                "dissent": audit_prop.payload.get("violations", []),
                "resolution": "HARD_BLOCK_DATA_AUDITOR",
            }
        )
    return disagreements


class _GraphPayload(TypedDict, total=False):
    session: ResearchSessionState
    ctx: SharedResearchContext
    runner_id: str | None
    dataset_requests: list[tuple[str, str]] | None
    requires_gpu: bool
    falsification_report: FalsificationReport | None
    output_dir: Path | None
    memory_path: Path | None


class ResearchOrchestrator:
    """Bounded LangGraph multi-agent research orchestrator (P5-301..P5-315)."""

    def __init__(
        self,
        *,
        retriever: HybridEvidenceRetriever | None = None,
        ledger: VersionedEvidenceLedger | None = None,
        memory: ScientificMemoryStore | None = None,
        sessions_dir: Path | None = None,
    ) -> None:
        if retriever is None or ledger is None:
            retriever, ledger = build_default_evidence_engine()
        self.retriever = retriever
        self.ledger = ledger
        self.memory = memory or build_default_scientific_memory()
        self.sessions_dir = sessions_dir or SESSIONS_DIR
        self.uses_langgraph = False
        self._compiled_graph = self._build_graph()

    def _log(self, session: ResearchSessionState, step: str, detail: dict[str, Any]) -> None:
        session.step_index += 1
        session.budget_used["steps"] = float(session.step_index)
        session.audit_log.append(
            {"step_index": session.step_index, "step": step, "timestamp_utc": _utc_now(), **detail}
        )
        session.updated_at_utc = _utc_now()

    def _record_proposal(self, session: ResearchSessionState, proposal: Any) -> None:
        check_session_budget(session, extra_steps=0, extra_proposals=1)
        session.proposals.append(proposal)
        session.budget_used["proposals"] = float(len(session.proposals))

    # ---- Graph Nodes ----

    def _node_evidence_and_domains(self, state: _GraphPayload) -> _GraphPayload:
        t0 = time.perf_counter()
        session = state["session"]
        ctx = state["ctx"]
        check_session_budget(session)

        ev_prop = ALL_SPECIALIST_AGENTS["EvidenceAgent"].run(ctx)
        self._record_proposal(session, ev_prop)
        session.evidence_ids = list(ev_prop.payload.get("record_ids", []))
        session.conflict_ids = list(ev_prop.payload.get("conflict_ids", []))

        for dom_agent in ("BiologyAgent", "PathologyAgent", "LongitudinalAgent", "MechanisticAgent"):
            prop = ALL_SPECIALIST_AGENTS[dom_agent].run(ctx)
            self._record_proposal(session, prop)

        session.budget_used["wall_sec"] += round(time.perf_counter() - t0, 4)
        self._log(
            session,
            "evidence_and_domain_specialists",
            {"n_evidence": len(session.evidence_ids), "n_conflicts": len(session.conflict_ids)},
        )
        return state

    def _node_hypothesis(self, state: _GraphPayload) -> _GraphPayload:
        session = state["session"]
        ctx = state["ctx"]
        if ctx.permission_mode == PermissionMode.READ_ONLY_EXPLORATION:
            return state
        check_session_budget(session)

        hyp_prop = ALL_SPECIALIST_AGENTS["HypothesisAgent"].run(ctx)
        self._record_proposal(session, hyp_prop)
        hyp = ScientificHypothesis.model_validate(hyp_prop.payload["hypothesis"])
        session.selected_hypothesis = hyp

        sci_prop = ALL_SPECIALIST_AGENTS["ScientificCriticAgent"].run(ctx, hypothesis=hyp)
        self._record_proposal(session, sci_prop)
        self._log(session, "hypothesis_and_initial_critique", {"hypothesis_id": hyp.hypothesis_id, "status": hyp.status})
        return state

    def _node_design_and_audit(self, state: _GraphPayload) -> _GraphPayload:
        session = state["session"]
        ctx = state["ctx"]
        if ctx.permission_mode not in {PermissionMode.EXPERIMENT_DESIGN, PermissionMode.HUMAN_APPROVED_EXECUTION}:
            return state
        if session.selected_hypothesis is None:
            return state
        check_session_budget(session)

        des_prop = ALL_SPECIALIST_AGENTS["ExperimentDesignerAgent"].run(
            ctx,
            hypothesis=session.selected_hypothesis,
            runner_id=state.get("runner_id"),
            dataset_requests=state.get("dataset_requests"),
            requires_gpu=bool(state.get("requires_gpu", False)),
        )
        self._record_proposal(session, des_prop)
        spec = ExperimentSpecification.model_validate(des_prop.payload["experiment_spec"])
        session.experiment_spec = spec

        audit_prop = ALL_SPECIALIST_AGENTS["DataAuditorAgent"].run(ctx, spec=spec)
        self._record_proposal(session, audit_prop)
        stat_prop = ALL_SPECIALIST_AGENTS["StatisticalCriticAgent"].run(ctx, spec=spec)
        self._record_proposal(session, stat_prop)

        if not spec.preregistration_valid:
            session.status = "BLOCKED"
        self._log(
            session,
            "experiment_design_and_audit",
            {"spec_id": spec.spec_id, "preregistration_valid": spec.preregistration_valid, "requires_approval": spec.requires_human_approval},
        )
        return state

    def _node_execution_and_falsification(self, state: _GraphPayload) -> _GraphPayload:
        session = state["session"]
        ctx = state["ctx"]
        spec = session.experiment_spec
        if ctx.permission_mode != PermissionMode.HUMAN_APPROVED_EXECUTION or spec is None:
            return state
        if not spec.preregistration_valid:
            session.status = "BLOCKED"
            return state

        # Human approval interrupt check (P5-311)
        approved = any(a.spec_id == spec.spec_id and a.decision == "APPROVED" for a in session.approvals)
        rejected = any(a.spec_id == spec.spec_id and a.decision == "REJECTED" for a in session.approvals)
        if rejected:
            session.status = "REJECTED"
            self._log(session, "human_approval_rejected", {"spec_id": spec.spec_id})
            return state
        if spec.requires_human_approval and not approved:
            session.status = "AWAITING_HUMAN_APPROVAL"
            self._log(
                session,
                "human_approval_interrupt",
                {"spec_id": spec.spec_id, "reasons": spec.human_approval_reasons},
            )
            return state

        check_session_budget(session)
        exec_prop = ALL_SPECIALIST_AGENTS["ExecutionAgent"].run(ctx, spec=spec)
        self._record_proposal(session, exec_prop)

        preregister_experiment_spec(spec, output_dir=(state.get("output_dir") or self.sessions_dir.parent))
        receipt, report = execute_and_falsify(
            spec,
            session_id=session.session_id,
            approvals=session.approvals,
            output_dir=(state.get("output_dir") or (ROOT / "artifacts" / "falsification")),
        )
        session.receipts.append(receipt)
        session.falsification_report_id = report.report_id
        state["falsification_report"] = report

        # Post-run critic evaluation
        stat_prop = ALL_SPECIALIST_AGENTS["StatisticalCriticAgent"].run(ctx, spec=spec, report=report)
        sci_prop = ALL_SPECIALIST_AGENTS["ScientificCriticAgent"].run(ctx, hypothesis=session.selected_hypothesis, report=report)
        self._record_proposal(session, stat_prop)
        self._record_proposal(session, sci_prop)

        # Persist immutable ScientificMemoryRecord (including negative results)
        if session.selected_hypothesis is not None:
            mem_rec = self.memory.record_experiment_outcome(
                hypothesis=session.selected_hypothesis,
                spec=spec,
                receipt=receipt,
                report=report,
            )
            session.memory_record_id = mem_rec.memory_id
            if state.get("memory_path") is not None:
                self.memory.save(state["memory_path"])

        self._log(
            session,
            "sandboxed_execution_and_falsification",
            {"receipt_id": receipt.receipt_id, "report_id": report.report_id, "verdict": report.verdict},
        )
        return state

    def _node_synthesis(self, state: _GraphPayload) -> _GraphPayload:
        session = state["session"]
        ctx = state["ctx"]
        session.disagreements = resolve_agent_disagreements(session)
        synth_prop = ALL_SPECIALIST_AGENTS["SynthesisAgent"].run(
            ctx,
            evidence_ids=session.evidence_ids,
            hypothesis=session.selected_hypothesis,
            report=state.get("falsification_report"),
        )
        self._record_proposal(session, synth_prop)
        if session.status not in {"AWAITING_HUMAN_APPROVAL", "REJECTED", "BLOCKED"}:
            session.status = "COMPLETED"
        self._log(session, "synthesis_complete", {"final_status": session.status, "n_disagreements": len(session.disagreements)})
        return state

    def _build_graph(self) -> Any:
        try:
            from langgraph.graph import END, START, StateGraph

            builder = StateGraph(_GraphPayload)
            builder.add_node("evidence_and_domains", self._node_evidence_and_domains)
            builder.add_node("hypothesis", self._node_hypothesis)
            builder.add_node("design_and_audit", self._node_design_and_audit)
            builder.add_node("execution_and_falsification", self._node_execution_and_falsification)
            builder.add_node("synthesis", self._node_synthesis)

            builder.add_edge(START, "evidence_and_domains")
            builder.add_edge("evidence_and_domains", "hypothesis")
            builder.add_edge("hypothesis", "design_and_audit")
            builder.add_edge("design_and_audit", "execution_and_falsification")
            builder.add_edge("execution_and_falsification", "synthesis")
            builder.add_edge("synthesis", END)
            self.uses_langgraph = True
            return builder.compile()
        except Exception:  # noqa: BLE001
            self.uses_langgraph = False
            return None

    def _invoke_pipeline(self, payload: _GraphPayload) -> _GraphPayload:
        if self._compiled_graph is not None:
            return self._compiled_graph.invoke(payload)
        state = self._node_evidence_and_domains(payload)
        state = self._node_hypothesis(state)
        state = self._node_design_and_audit(state)
        state = self._node_execution_and_falsification(state)
        state = self._node_synthesis(state)
        return state

    def save_session(self, session: ResearchSessionState) -> Path:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self.sessions_dir / f"{session.session_id}.json"
        path.write_text(json.dumps(session.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
        return path

    def load_session(self, session_id: str) -> ResearchSessionState:
        path = self.sessions_dir / f"{session_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Research session '{session_id}' not found at {path}.")
        return ResearchSessionState.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def run_session(
        self,
        prompt: str,
        *,
        permission_mode: PermissionMode = PermissionMode.READ_ONLY_EXPLORATION,
        seed: int = 42,
        runner_id: str | None = None,
        dataset_requests: list[tuple[str, str]] | None = None,
        requires_gpu: bool = False,
        approvals: list[HumanApprovalRecord] | None = None,
        output_dir: Path | None = None,
        memory_path: Path | None = None,
        persist: bool = True,
    ) -> tuple[ResearchSessionState, FalsificationReport | None]:
        """Run a full bounded multi-agent research session with LangGraph routing (P5-301..P5-313)."""
        q_hash = _sha256_obj({"prompt": prompt, "mode": permission_mode.value, "seed": seed, "runner": runner_id})[:10].upper()
        session_id = f"SESS-{q_hash}"
        question = ResearchQuestion(
            question_id=f"RQ-{q_hash[:8]}",
            prompt=prompt,
            biological_scope="LUAD",
            trigger_source="researcher",
            created_at_utc=_utc_now(),
        )
        session = ResearchSessionState(
            session_id=session_id,
            question=question,
            permission_mode=permission_mode,
            approvals=list(approvals or []),
            replay_seed=int(seed),
            created_at_utc=_utc_now(),
            updated_at_utc=_utc_now(),
        )
        ctx = SharedResearchContext(
            session_id=session_id,
            question=question,
            permission_mode=permission_mode,
            retriever=self.retriever,
            ledger=self.ledger,
            memory=self.memory,
            capability_report=evaluate_capability_gates(),
            seed=int(seed),
        )
        final_state = self._invoke_pipeline(
            {
                "session": session,
                "ctx": ctx,
                "runner_id": runner_id,
                "dataset_requests": dataset_requests,
                "requires_gpu": requires_gpu,
                "falsification_report": None,
                "output_dir": output_dir,
                "memory_path": memory_path,
            }
        )
        final_session = final_state["session"]
        if persist:
            self.save_session(final_session)
        return final_session, final_state.get("falsification_report")

    def approve_session(
        self,
        session_id: str,
        *,
        approver_id: str,
        decision: str = "APPROVED",
        rationale: str = "",
        output_dir: Path | None = None,
    ) -> tuple[ResearchSessionState, FalsificationReport | None]:
        """Record human approval/rejection and resume an interrupted session (P5-311)."""
        session = self.load_session(session_id)
        if session.experiment_spec is None:
            raise ValueError(f"Session '{session_id}' has no ExperimentSpecification awaiting approval.")
        rec = HumanApprovalRecord(
            approval_id=f"APPR-{_sha256_obj({'s': session_id, 'u': approver_id, 'd': decision})[:8].upper()}",
            session_id=session_id,
            spec_id=session.experiment_spec.spec_id,
            approver_id=approver_id,
            decision=decision.upper(),
            rationale=rationale,
            approved_at_utc=_utc_now(),
        )
        session.approvals.append(rec)
        if decision.upper() == "REJECTED":
            session.status = "REJECTED"
            self._log(session, "human_approval_rejected", {"approval_id": rec.approval_id, "approver_id": approver_id})
            self.save_session(session)
            return session, None

        # Resume execution with recorded approval
        session.status = "APPROVED_RESUMING"
        ctx = SharedResearchContext(
            session_id=session.session_id,
            question=session.question,
            permission_mode=PermissionMode.HUMAN_APPROVED_EXECUTION,
            retriever=self.retriever,
            ledger=self.ledger,
            memory=self.memory,
            capability_report=evaluate_capability_gates(),
            seed=session.replay_seed,
        )
        session.permission_mode = PermissionMode.HUMAN_APPROVED_EXECUTION
        state: _GraphPayload = {"session": session, "ctx": ctx, "falsification_report": None, "output_dir": output_dir}
        state = self._node_execution_and_falsification(state)
        state = self._node_synthesis(state)
        self.save_session(state["session"])
        return state["session"], state.get("falsification_report")

    def replay_session(
        self,
        session: ResearchSessionState,
        *,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Deterministically replay a recorded ResearchSessionState and verify hash & verdict equality (P5-312)."""
        runner_id = session.experiment_spec.protocol.runner_id if session.experiment_spec else None
        dataset_requests = (
            [(d.dataset_id, d.role) for d in session.experiment_spec.eligible_datasets]
            if session.experiment_spec
            else None
        )
        requires_gpu = bool(session.experiment_spec.protocol.requires_gpu) if session.experiment_spec else False

        replayed, rep_report = self.run_session(
            session.question.prompt,
            permission_mode=session.permission_mode,
            seed=session.replay_seed,
            runner_id=runner_id,
            dataset_requests=dataset_requests,
            requires_gpu=requires_gpu,
            approvals=list(session.approvals),
            output_dir=output_dir,
            persist=False,
        )
        orig_cfg = session.experiment_spec.config_sha256 if session.experiment_spec else ""
        rep_cfg = replayed.experiment_spec.config_sha256 if replayed.experiment_spec else ""
        orig_out = [r.output_sha256 for r in session.receipts]
        rep_out = [r.output_sha256 for r in replayed.receipts]
        exact_match = (
            orig_cfg == rep_cfg
            and orig_out == rep_out
            and session.falsification_report_id == replayed.falsification_report_id
            and session.status == replayed.status
        )
        return {
            "session_id": session.session_id,
            "replay_deterministic_match": exact_match,
            "original_config_sha256": orig_cfg,
            "replayed_config_sha256": rep_cfg,
            "original_output_sha256s": orig_out,
            "replayed_output_sha256s": rep_out,
            "original_falsification_report_id": session.falsification_report_id,
            "replayed_falsification_report_id": replayed.falsification_report_id,
            "replayed_verdict": rep_report.verdict if rep_report else None,
        }


def run_agent_benchmarks(orchestrator: ResearchOrchestrator | None = None) -> dict[str, Any]:
    """Run deterministic evaluation benchmarks across all 12 bounded specialist agents (P5-315)."""
    orch = orchestrator or ResearchOrchestrator()
    sess, rep = orch.run_session(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        permission_mode=PermissionMode.HUMAN_APPROVED_EXECUTION,
        seed=42,
        runner_id="molecular_pathway_disagreement_audit",
        persist=False,
    )
    agents_participated = sorted({p.agent_name for p in sess.proposals})
    return {
        "uses_langgraph": orch.uses_langgraph,
        "total_agents_registered": len(ALL_SPECIALIST_AGENTS),
        "agents_participated_count": len(agents_participated),
        "agents_participated": agents_participated,
        "all_12_agents_verified": len(agents_participated) == 12,
        "session_status": sess.status,
        "verdict": rep.verdict if rep else None,
        "all_proposals_typed": all(bool(p.proposal_id and p.proposal_type) for p in sess.proposals),
    }
