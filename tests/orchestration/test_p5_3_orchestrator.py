"""ATHENA Phase 5.3 Acceptance Suite (P5-301..P5-315): Agent Governance & Deterministic Replay.

Covers blueprint exit gates #7 (`test_agent_governance`) and #8 (`test_workflow_replay`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from athena_contracts import PermissionMode
from athena_orchestration import (
    ALL_SPECIALIST_AGENTS,
    AgentPermissionError,
    ExecutionBudgetExceededError,
    ProtectedPathWriteError,
    ResearchOrchestrator,
    assert_agent_permission,
    assert_agent_write_isolated,
    check_session_budget,
    load_agent_manifests,
    run_agent_benchmarks,
)


def test_agent_governance(tmp_path: Path) -> None:
    """Exit Gate #7: 12 bounded agents enforce RBAC, capability gates, write isolation, budgets, and human approval."""
    manifests = load_agent_manifests()
    assert len(ALL_SPECIALIST_AGENTS) == 12
    assert set(manifests["agents"].keys()) == set(ALL_SPECIALIST_AGENTS.keys())

    # 1. ExecutionAgent cannot run in READ_ONLY_EXPLORATION mode
    with pytest.raises(AgentPermissionError):
        assert_agent_permission(
            "ExecutionAgent",
            permission_mode=PermissionMode.READ_ONLY_EXPLORATION,
            tool_name="sandboxed_deterministic_runner",
        )

    # 2. Agent cannot invoke locked capability gate (PATHOLOGY_PHENOTYPING_VALIDATED is LOCKED_SCIENTIFIC_FAILURE)
    with pytest.raises(AgentPermissionError):
        assert_agent_permission(
            "PathologyAgent",
            permission_mode=PermissionMode.READ_ONLY_EXPLORATION,
            tool_name="pathology_metadata_read",
            required_capability_id="PATHOLOGY_PHENOTYPING_VALIDATED",
        )

    # 3. Write isolation blocks every specialist agent from mutating protected paths (P5-314)
    for protected_target in (
        "configs/hypotheses/H1.3.yaml",
        "configs/capabilities/SCIENTIFIC_AUTONOMY_ENABLED.yaml",
        "data/manifests/raw_data_manifest.json",
        "artifacts/falsification/tamper.json",
    ):
        with pytest.raises(ProtectedPathWriteError):
            assert_agent_write_isolated("SynthesisAgent", protected_target)

    # 4. Human approval interrupt blocks gated GPU run until explicit APPROVED record (P5-311)
    orch = ResearchOrchestrator(sessions_dir=tmp_path / "sessions")
    sess, rep = orch.run_session(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        permission_mode=PermissionMode.HUMAN_APPROVED_EXECUTION,
        seed=42,
        runner_id="molecular_pathway_disagreement_audit",
        requires_gpu=True,
        output_dir=tmp_path / "falsification",
        persist=True,
    )
    assert sess.status == "AWAITING_HUMAN_APPROVAL"
    assert rep is None
    assert len(sess.receipts) == 0

    # Approve and resume -> executes cleanly and emits receipt + falsification report
    resumed_sess, resumed_rep = orch.approve_session(
        sess.session_id,
        approver_id="researcher-lead",
        decision="APPROVED",
        rationale="Approved scoped audit run.",
        output_dir=tmp_path / "falsification",
    )
    assert resumed_sess.status == "COMPLETED"
    assert resumed_rep is not None
    assert len(resumed_sess.receipts) == 1
    assert len(resumed_sess.approvals) == 1

    # 5. Budget enforcement guard (P5-310)
    exhausted = resumed_sess.model_copy(update={"budget_used": {"steps": 99.0, "wall_sec": 1.0, "proposals": 1.0}})
    with pytest.raises(ExecutionBudgetExceededError):
        check_session_budget(exhausted)

    # 6. All 12 specialist agents benchmark (P5-315)
    bench = run_agent_benchmarks(orch)
    assert bench["all_12_agents_verified"] is True
    assert bench["all_proposals_typed"] is True
    assert bench["session_status"] == "COMPLETED"


def test_workflow_replay(tmp_path: Path) -> None:
    """Exit Gate #8: replaying a recorded ResearchSessionState reproduces identical hashes and verdicts."""
    orch = ResearchOrchestrator(sessions_dir=tmp_path / "sessions")
    sess, rep = orch.run_session(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        permission_mode=PermissionMode.HUMAN_APPROVED_EXECUTION,
        seed=42,
        runner_id="molecular_pathway_disagreement_audit",
        output_dir=tmp_path / "falsification",
        persist=True,
    )
    assert sess.status == "COMPLETED"
    assert rep is not None

    replay = orch.replay_session(sess, output_dir=tmp_path / "falsification_replay")
    assert replay["replay_deterministic_match"] is True
    assert replay["original_config_sha256"] == replay["replayed_config_sha256"]
    assert replay["original_output_sha256s"] == replay["replayed_output_sha256s"]
    assert replay["original_falsification_report_id"] == replay["replayed_falsification_report_id"]
    assert replay["replayed_verdict"] == rep.verdict
