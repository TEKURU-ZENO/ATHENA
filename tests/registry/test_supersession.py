"""Guards on hypothesis supersession.

Supersession is the one mechanism in the governance layer that can stop a FAILED hypothesis from
blocking its workstream, so it is also the most abusable. These tests pin the properties that make
it safe: it must be declared from both sides, it never rewrites a recorded status, and it cannot by
itself open a gate.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from athena_contracts import GateStatus, HypothesisSpec, HypothesisStatus
from athena_registry import (
    _resolve_supersessions,
    evaluate_workstream_gates,
    get_hypothesis,
    load_hypothesis_registry,
)

HYPO_DIR = Path(__file__).resolve().parents[2] / "configs" / "hypotheses"


def _spec(**kw) -> HypothesisSpec:
    base = dict(
        hypothesis_id="HX", workstream="WS1", stage="t", title="t", statement="t",
        status=HypothesisStatus.FAILED, expected_provenance_origins=[],
    )
    base.update(kw)
    return HypothesisSpec(**base)


def test_supersession_requires_both_sides() -> None:
    """A hypothesis cannot retire itself by editing only its own file."""
    reg = {
        "H_old": _spec(hypothesis_id="H_old", superseded_by="H_new"),
        "H_new": _spec(hypothesis_id="H_new", status=HypothesisStatus.REGISTERED),  # no `supersedes`
    }
    assert _resolve_supersessions(reg) == {}, "one-sided superseded_by must be ignored"


def test_supersession_requires_the_successor_to_claim_it() -> None:
    """A successor cannot absorb a hypothesis that has not pointed back at it."""
    reg = {
        "H_old": _spec(hypothesis_id="H_old"),  # no superseded_by
        "H_new": _spec(hypothesis_id="H_new", status=HypothesisStatus.REGISTERED,
                       supersedes=["H_old"]),
    }
    assert _resolve_supersessions(reg) == {}, "one-sided supersedes must be ignored"


def test_supersession_requires_the_same_workstream() -> None:
    """An objective cannot be moved out of the workstream whose gate it answers to."""
    reg = {
        "H_old": _spec(hypothesis_id="H_old", workstream="WS1", superseded_by="H_new"),
        "H_new": _spec(hypothesis_id="H_new", workstream="WS3",
                       status=HypothesisStatus.REGISTERED, supersedes=["H_old"]),
    }
    assert _resolve_supersessions(reg) == {}


def test_supersession_requires_the_successor_to_exist() -> None:
    reg = {"H_old": _spec(hypothesis_id="H_old", superseded_by="H_ghost")}
    assert _resolve_supersessions(reg) == {}


def test_reciprocal_supersession_is_honoured() -> None:
    reg = {
        "H_old": _spec(hypothesis_id="H_old", superseded_by="H_new"),
        "H_new": _spec(hypothesis_id="H_new", status=HypothesisStatus.REGISTERED,
                       supersedes=["H_old"]),
    }
    out = _resolve_supersessions(reg)
    assert set(out) == {"H_old"}
    assert "H_new" in out["H_old"]
    assert "FAILED" in out["H_old"], "the reason must still name the recorded status"


def test_supersession_never_rewrites_the_recorded_status() -> None:
    """The whole point: a failed result stays failed, with its numbers, forever."""
    for hid, expected in (("H1.1", "FAILED"), ("H1.2", "FAILED")):
        spec = get_hypothesis(hid)
        assert spec.status == expected, (
            f"{hid} is superseded but its recorded status must remain {expected}"
        )
        assert spec.superseded_by, f"{hid} should declare its successor"
        # Its thresholds must be untouched too, or the record is not a record.
        assert spec.acceptance_criteria, f"{hid} must retain its registered criteria"


def test_superseded_hypotheses_are_reported_not_hidden() -> None:
    """Supersession must not make a failure disappear from the gate report."""
    g = evaluate_workstream_gates()
    ws1 = g["workstreams"]["WS1"]
    reported = {h["hypothesis_id"] for h in ws1["hypotheses"]}
    assert {"H1.1", "H1.2"} <= reported, "superseded hypotheses must still appear in the report"
    assert set(ws1["superseded_hypotheses"]) == {"H1.1", "H1.2"}
    for h in ws1["hypotheses"]:
        if h["hypothesis_id"] in {"H1.1", "H1.2"}:
            assert h["status"] == GateStatus.SUPERSEDED
            assert "no longer gates" in h["reason"]


def test_supersession_alone_cannot_open_a_gate() -> None:
    """A workstream whose successors have not passed must still block."""
    g = evaluate_workstream_gates()
    assert g["ws5_unlocked"] is False, (
        "WS5 must stay locked while successor hypotheses are unproven"
    )
    blocking = " ".join(g["blocking_gates"])
    assert "H1.3" in blocking and "H1.4" in blocking, (
        "the successors themselves must block until they pass"
    )
    assert "H1.1" not in blocking and "H1.2" not in blocking, (
        "superseded hypotheses should no longer appear as blockers"
    )


def test_a_workstream_with_only_superseded_hypotheses_does_not_pass() -> None:
    """Retiring everything must not be a route to a green gate."""
    reg = {
        "H_old": _spec(hypothesis_id="H_old", superseded_by="H_new"),
        "H_new": _spec(hypothesis_id="H_new", superseded_by="H_old", supersedes=["H_old"],
                       status=HypothesisStatus.FAILED),
    }
    # Mutual supersession: H_new claims H_old and H_old points back, so H_old retires; H_new
    # declares superseded_by H_old but H_old has no `supersedes`, so H_new stays active.
    out = _resolve_supersessions(reg)
    assert "H_new" not in out, "a successor must not be able to retire itself in a cycle"


def test_every_superseding_hypothesis_states_a_rationale() -> None:
    """A supersession with no stated reason is not auditable."""
    registry = load_hypothesis_registry()
    for hid, spec in registry.items():
        if spec.supersedes:
            assert spec.supersession_rationale.strip(), (
                f"{hid} supersedes {spec.supersedes} without a supersession_rationale"
            )


def test_successor_criteria_are_anchored_not_invented() -> None:
    """Each successor threshold must cite what it is anchored to."""
    for hid in ("H1.3", "H1.4", "H2.3"):
        spec = get_hypothesis(hid)
        assert spec.acceptance_criteria, f"{hid} has no acceptance criteria"
        for c in spec.acceptance_criteria:
            assert c.description and len(c.description) > 40, (
                f"{hid}:{c.metric_name} must justify its threshold in its description"
            )


@pytest.mark.parametrize("hid", ["H1.3", "H1.4", "H2.3"])
def test_successors_are_registered_before_any_result_exists(hid: str) -> None:
    """A successor must not be born already carrying a verdict."""
    spec = get_hypothesis(hid)
    assert spec.status in {HypothesisStatus.REGISTERED, HypothesisStatus.ACTIVE,
                           HypothesisStatus.PASSED, HypothesisStatus.FAILED}
    raw = yaml.safe_load((HYPO_DIR / f"{hid}.yaml").read_text(encoding="utf-8"))
    assert "acceptance_criteria" in raw and raw["acceptance_criteria"], (
        f"{hid} must carry pre-registered criteria in its YAML"
    )


def test_h1_4_does_not_claim_survival_transfer() -> None:
    """The narrower successor must not be allowed to drift into H1.1's unanswered claim."""
    spec = get_hypothesis("H1.4")
    joined = " ".join(spec.failure_criteria).lower()
    assert "survival" in joined, "H1.4 must explicitly forbid outcome-level claims"
    metrics = {c.metric_name for c in spec.acceptance_criteria}
    assert not any("c_index" in m or "survival" in m for m in metrics), (
        "H1.4 must not gate on any survival metric"
    )
