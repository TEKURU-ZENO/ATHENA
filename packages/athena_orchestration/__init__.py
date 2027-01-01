"""ATHENA Phase 5.3 Multi-Agent Scientific Research Orchestrator Package."""

from athena_orchestration.agents import ALL_SPECIALIST_AGENTS, BaseSpecialistAgent, SharedResearchContext
from athena_orchestration.graph import (
    ResearchOrchestrator,
    resolve_agent_disagreements,
    run_agent_benchmarks,
)
from athena_orchestration.permissions import (
    AgentPermissionError,
    ExecutionBudgetExceededError,
    ProtectedPathWriteError,
    assert_agent_permission,
    assert_agent_write_isolated,
    check_session_budget,
    load_agent_manifests,
)

__all__ = [
    "ALL_SPECIALIST_AGENTS",
    "AgentPermissionError",
    "BaseSpecialistAgent",
    "ExecutionBudgetExceededError",
    "ProtectedPathWriteError",
    "ResearchOrchestrator",
    "SharedResearchContext",
    "assert_agent_permission",
    "assert_agent_write_isolated",
    "check_session_budget",
    "load_agent_manifests",
    "resolve_agent_disagreements",
    "run_agent_benchmarks",
]
