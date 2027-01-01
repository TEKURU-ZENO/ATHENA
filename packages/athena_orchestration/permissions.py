"""ATHENA Phase 5.3 Permission, Capability, Budget & Write-Isolation Guards (P5-308, P5-310, P5-314)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from athena_contracts import PermissionMode, ResearchSessionState
from athena_registry import CapabilityGateLockedError, GovernanceError, evaluate_capability_gates, require_capability

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "configs" / "agents" / "agent_manifests.yaml"


class AgentPermissionError(GovernanceError):
    """Raised when an agent attempts an unauthorized tool, mode, or capability action."""


class ProtectedPathWriteError(GovernanceError):
    """Raised when any specialist agent attempts to write to a protected repository path (P5-314)."""


class ExecutionBudgetExceededError(GovernanceError):
    """Raised when a session exceeds its step, proposal, or wall-time budget (P5-310)."""


def load_agent_manifests(path: Path | None = None) -> dict[str, Any]:
    target = path or MANIFEST_PATH
    if not target.exists():
        raise FileNotFoundError(f"Agent manifest file missing: {target}")
    return yaml.safe_load(target.read_text(encoding="utf-8")) or {}


def assert_agent_permission(
    agent_name: str,
    *,
    permission_mode: PermissionMode,
    tool_name: str | None = None,
    required_capability_id: str | None = None,
    manifests: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enforce agent allowlist, permission mode, and capability gate before any tool call (P5-308)."""
    data = manifests or load_agent_manifests()
    spec = data.get("agents", {}).get(agent_name)
    if spec is None:
        raise AgentPermissionError(f"Unknown specialist agent '{agent_name}' not declared in agent_manifests.yaml.")

    allowed_modes = set(spec.get("allowed_modes", []))
    if permission_mode.value not in allowed_modes:
        raise AgentPermissionError(
            f"Agent '{agent_name}' is not permitted under PermissionMode='{permission_mode.value}'. "
            f"Allowed modes: {sorted(allowed_modes)}."
        )

    if tool_name is not None:
        allowed_tools = set(spec.get("allowed_tools", []))
        if tool_name not in allowed_tools:
            raise AgentPermissionError(
                f"Agent '{agent_name}' attempted unauthorized tool '{tool_name}'. "
                f"Allowed tools: {sorted(allowed_tools)}."
            )

    cap_result: dict[str, Any] | None = None
    if required_capability_id:
        try:
            cap_result = require_capability(required_capability_id, action=f"{agent_name}:{tool_name or 'action'}")
        except CapabilityGateLockedError as exc:
            raise AgentPermissionError(str(exc)) from exc

    return {
        "agent_name": agent_name,
        "permission_mode": permission_mode.value,
        "tool_name": tool_name,
        "capability_verified": cap_result["capability_id"] if cap_result else None,
        "live_capability_snapshot": evaluate_capability_gates()["active_capabilities"],
    }


def assert_agent_write_isolated(
    agent_name: str,
    target_path: str | Path,
    *,
    manifests: dict[str, Any] | None = None,
) -> None:
    """Hard write-isolation guard: specialist agents can NEVER write to protected paths (P5-314)."""
    data = manifests or load_agent_manifests()
    protected = [p.replace("\\", "/").strip("/") for p in data.get("protected_write_prefixes", [])]

    p = Path(target_path)
    try:
        rel = p.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        rel = str(target_path).replace("\\", "/").lstrip("./")

    for prefix in protected:
        if rel == prefix or rel.startswith(prefix + "/"):
            raise ProtectedPathWriteError(
                f"Write-isolation violation: agent '{agent_name}' is forbidden from mutating protected path "
                f"'{rel}' (matched prefix '{prefix}'). Agents may emit typed AgentProposal objects only."
            )

    # Proposal-only isolation: specialist agents never get direct write access to repo files at all.
    raise ProtectedPathWriteError(
        f"Proposal-only isolation: specialist agent '{agent_name}' has no direct filesystem write permission "
        f"(attempted '{rel}'). Only deterministic athena_registry / FalsificationEngine may persist outputs."
    )


def check_session_budget(session: ResearchSessionState, *, extra_steps: int = 1, extra_proposals: int = 0) -> None:
    """Enforce session step, proposal, and wall-time budgets (P5-310)."""
    next_steps = session.budget_used.get("steps", 0.0) + extra_steps
    next_props = session.budget_used.get("proposals", 0.0) + extra_proposals
    wall = session.budget_used.get("wall_sec", 0.0)
    if next_steps > session.budget_limits.get("max_steps", 30.0):
        raise ExecutionBudgetExceededError(f"Session '{session.session_id}' exceeded max_steps budget.")
    if next_props > session.budget_limits.get("max_proposals", 25.0):
        raise ExecutionBudgetExceededError(f"Session '{session.session_id}' exceeded max_proposals budget.")
    if wall > session.budget_limits.get("max_wall_sec", 180.0):
        raise ExecutionBudgetExceededError(f"Session '{session.session_id}' exceeded max_wall_sec budget.")
