"""ATHENA Phase 6.3/6.4 (P6-313, P6-314, P6-402, P6-403): State-Action Support Coverage & Masks."""

from __future__ import annotations

from typing import Any

import numpy as np

from athena_rl import ACTIONS


def audit_state_action_support(
    states: np.ndarray,
    actions: np.ndarray,
    *,
    n_actions: int = len(ACTIONS),
    n_burden_bins: int = 4,
    n_tox_bins: int = 3,
    min_cell_count: int = 5,
) -> dict[str, Any]:
    """Quantify offline dataset state-action coverage and identify unsupported regions (P6-313, P6-314, P6-402)."""
    s = np.asarray(states, dtype=float)
    a = np.asarray(actions, dtype=int)

    burden = np.clip(s[:, 0], 0.0, 3.0)
    tox = np.clip(s[:, 2], 0.0, 3.0)
    b_edges = np.linspace(0.0, 2.0, n_burden_bins + 1)
    t_edges = np.linspace(0.0, 1.5, n_tox_bins + 1)

    b_idx = np.clip(np.digitize(burden, b_edges) - 1, 0, n_burden_bins - 1)
    t_idx = np.clip(np.digitize(tox, t_edges) - 1, 0, n_tox_bins - 1)

    counts = np.zeros((n_burden_bins, n_tox_bins, n_actions), dtype=int)
    for bi, ti, ai in zip(b_idx, t_idx, a):
        if 0 <= ai < n_actions:
            counts[bi, ti, ai] += 1

    occupied_states = int(np.sum(np.sum(counts, axis=2) > 0))
    total_sa_cells = int(occupied_states * n_actions)
    supported_sa_cells = int(np.sum(counts >= min_cell_count))
    coverage_rate = float(supported_sa_cells / max(total_sa_cells, 1))

    action_counts = {f"u={ACTIONS[i]:.2f}": int(np.sum(a == i)) for i in range(n_actions)}
    action_shares = {k: round(v / max(len(a), 1), 4) for k, v in action_counts.items()}

    unsupported_regions: list[dict[str, Any]] = []
    for bi in range(n_burden_bins):
        for ti in range(n_tox_bins):
            if int(np.sum(counts[bi, ti])) == 0:
                continue
            for ai in range(n_actions):
                if counts[bi, ti, ai] < min_cell_count:
                    unsupported_regions.append(
                        {
                            "burden_bin": int(bi),
                            "toxicity_bin": int(ti),
                            "action_dose": ACTIONS[ai],
                            "count": int(counts[bi, ti, ai]),
                        }
                    )

    return {
        "n_transitions": int(len(a)),
        "occupied_state_bins": occupied_states,
        "supported_state_action_cells": supported_sa_cells,
        "total_occupied_state_action_cells": total_sa_cells,
        "state_action_coverage_rate": round(coverage_rate, 4),
        "action_counts": action_counts,
        "action_shares": action_shares,
        "n_unsupported_cells": len(unsupported_regions),
        "unsupported_cells_sample": unsupported_regions[:12],
    }


def compute_behaviour_action_probs(
    states_ref: np.ndarray,
    actions_ref: np.ndarray,
    query_state: np.ndarray,
    *,
    n_actions: int = len(ACTIONS),
    bandwidth: float = 0.75,
) -> tuple[np.ndarray, float]:
    """Fixed-bandwidth Gaussian kernel estimate of behaviour policy pi_b(a | s) and Kish ESS."""
    sd = np.std(states_ref, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    d = np.linalg.norm((states_ref - query_state) / sd, axis=1)
    w = np.exp(-0.5 * (d / max(bandwidth, 1e-3)) ** 2)
    sw = float(np.sum(w))
    if sw <= 1e-12:
        return np.full(n_actions, 1.0 / n_actions), 0.0
    ess = float((sw ** 2) / max(float(np.sum(w ** 2)), 1e-12))
    probs = np.zeros(n_actions, dtype=float)
    np.add.at(probs, np.clip(actions_ref.astype(int), 0, n_actions - 1), w)
    tot = float(np.sum(probs))
    return (probs / tot if tot > 0 else np.full(n_actions, 1.0 / n_actions)), ess


def supported_action_mask(
    pi_b: np.ndarray,
    ess: float,
    *,
    min_action_prob: float = 0.08,
    min_ess: float = 8.0,
) -> tuple[np.ndarray, bool]:
    """Return boolean mask over supported actions and whether the policy MUST abstain (P6-403, P6-412)."""
    if ess < min_ess:
        return np.zeros(len(pi_b), dtype=bool), True
    mask = np.asarray(pi_b, dtype=float) >= min_action_prob
    if not np.any(mask):
        return mask, True
    return mask, False
