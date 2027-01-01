"""ATHENA Phase 6.4 (P6-403, P6-411, P6-412): Support-Constrained Conservative Policy & Low-Support Abstention."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from athena_rl import ACTIONS, CQLAgent
from athena_rl.support import compute_behaviour_action_probs, supported_action_mask


class SupportConstrainedPolicy:
    """Wraps a CQLAgent with hard behaviour-support action masking and explicit low-support abstention (P6-411, P6-412)."""

    def __init__(
        self,
        agent: CQLAgent,
        ref_states: np.ndarray,
        ref_actions: np.ndarray,
        *,
        min_action_prob: float = 0.08,
        min_ess: float = 8.0,
        bandwidth: float = 0.75,
        temperature: float = 0.35,
    ) -> None:
        self.agent = agent
        self.ref_states = np.asarray(ref_states, dtype=np.float32)
        self.ref_actions = np.asarray(ref_actions, dtype=np.int64)
        self.min_action_prob = min_action_prob
        self.min_ess = min_ess
        self.bandwidth = bandwidth
        self.temperature = temperature

    @property
    def q(self) -> Any:
        return self.agent.q

    def q_values(self, state: np.ndarray) -> np.ndarray:
        assert self.agent.q is not None
        with torch.no_grad():
            return self.agent.q(torch.tensor(state[None, :], dtype=torch.float32))[0].numpy()

    def act_with_abstention(self, state: np.ndarray) -> tuple[int, bool, float]:
        """Return (action_index_or_-1, abstained, ess)."""
        pi_b, ess = compute_behaviour_action_probs(
            self.ref_states,
            self.ref_actions,
            state,
            n_actions=len(ACTIONS),
            bandwidth=self.bandwidth,
        )
        mask, abstain = supported_action_mask(
            pi_b, ess, min_action_prob=self.min_action_prob, min_ess=self.min_ess
        )
        if abstain:
            return -1, True, ess
        qv = self.q_values(state)
        masked_q = np.where(mask, qv, -1e9)
        return int(np.argmax(masked_q)), False, ess

    def act(self, state: np.ndarray) -> int:
        """Deterministic action for FQE/rollout: falls back to highest-support behaviour action if abstaining."""
        a, abstained, _ = self.act_with_abstention(state)
        if not abstained:
            return a
        pi_b, _ = compute_behaviour_action_probs(
            self.ref_states, self.ref_actions, state, n_actions=len(ACTIONS), bandwidth=self.bandwidth
        )
        return int(np.argmax(pi_b))

    def action_probs(self, state: np.ndarray) -> np.ndarray:
        """Smooth support-constrained policy probabilities pi_e(a | s) for IS/WIS/DR-OPE."""
        pi_b, ess = compute_behaviour_action_probs(
            self.ref_states, self.ref_actions, state, n_actions=len(ACTIONS), bandwidth=self.bandwidth
        )
        mask, abstain = supported_action_mask(
            pi_b, ess, min_action_prob=self.min_action_prob, min_ess=self.min_ess
        )
        if abstain:
            return pi_b
        qv = self.q_values(state)
        scaled = (qv - float(np.max(qv[mask]))) / max(self.temperature, 1e-3)
        ex = np.where(mask, np.exp(np.clip(scaled, -20.0, 0.0)), 0.0)
        tot = float(np.sum(ex))
        return ex / tot if tot > 1e-12 else pi_b


def compute_action_diagnostics(actions: list[int]) -> dict[str, Any]:
    """Compute action distribution, Shannon entropy (nats), and collapse check (P6-404)."""
    valid = [a for a in actions if 0 <= a < len(ACTIONS)]
    n = max(len(valid), 1)
    dist = {f"u={ACTIONS[i]:.2f}": round(sum(1 for a in valid if a == i) / n, 4) for i in range(len(ACTIONS))}
    ent = 0.0
    for p in dist.values():
        if p > 0:
            ent -= p * math.log(p)
    return {"action_distribution": dist, "action_entropy": round(ent, 4)}


class SupportConstrainedEnsemblePolicy:
    """Lower-confidence-bound (LCB) Q-ensemble restricted strictly to supported behaviour actions (P6-411).

    Takes min_m Q_m(s, a) inside the behaviour support mask to reduce Q-extrapolation variance across
    random seeds without modifying the simulator reward function.
    """

    def __init__(self, members: list[SupportConstrainedPolicy]) -> None:
        if not members:
            raise ValueError("Ensemble requires at least one SupportConstrainedPolicy member.")
        self.members = members
        self.ref_states = members[0].ref_states
        self.ref_actions = members[0].ref_actions
        self.min_action_prob = members[0].min_action_prob
        self.min_ess = members[0].min_ess
        self.bandwidth = members[0].bandwidth

    def lcb_q_values(self, state: np.ndarray) -> np.ndarray:
        qs = np.stack([m.q_values(state) for m in self.members], axis=0)
        return np.min(qs, axis=0)

    def act_with_abstention(self, state: np.ndarray) -> tuple[int, bool, float]:
        pi_b, ess = compute_behaviour_action_probs(
            self.ref_states, self.ref_actions, state, n_actions=len(ACTIONS), bandwidth=self.bandwidth
        )
        mask, abstain = supported_action_mask(
            pi_b, ess, min_action_prob=self.min_action_prob, min_ess=self.min_ess
        )
        if abstain:
            return -1, True, ess
        lcb = self.lcb_q_values(state)
        return int(np.argmax(np.where(mask, lcb, -1e9))), False, ess

    def act(self, state: np.ndarray) -> int:
        a, abst, _ = self.act_with_abstention(state)
        if not abst:
            return a
        pi_b, _ = compute_behaviour_action_probs(
            self.ref_states, self.ref_actions, state, n_actions=len(ACTIONS), bandwidth=self.bandwidth
        )
        return int(np.argmax(pi_b))
