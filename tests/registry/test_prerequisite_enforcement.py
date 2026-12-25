"""Tests for prerequisite enforcement added in Stage 3.3.

`prerequisite_hypotheses` and `prerequisite_workstreams` were declared throughout the registry but
nothing checked them, so a hypothesis could be run and recorded before the work it depends on had
passed. These tests pin the enforcement and, importantly, the rule that supersession alone does not
satisfy a prerequisite.
"""

from __future__ import annotations

import pytest

from athena_contracts import GateStatus, HypothesisStatus
from athena_registry import (
    PrerequisiteNotSatisfiedError,
    evaluate_workstream_gates,
    get_hypothesis,
    load_hypothesis_registry,
    prepare_registered_run,
    verify_prerequisites,
)


def test_prerequisites_are_actually_checked_somewhere():
    """Regression guard: the whole point is that these fields are no longer decorative."""
    import inspect

    import athena_registry

    src = inspect.getsource(athena_registry)
    assert "prerequisite_hypotheses" in src
    assert "prerequisite_workstreams" in src
    assert "verify_prerequisites" in src


def test_prepare_registered_run_calls_prerequisite_check():
    import inspect

    from athena_registry import prepare_registered_run as prr

    assert "verify_prerequisites" in inspect.getsource(prr)


def test_hypothesis_with_no_prerequisites_is_allowed():
    spec = get_hypothesis("H2.3")
    assert spec.prerequisite_hypotheses == []
    out = verify_prerequisites(spec)
    assert out["n_checked"] == len(out["satisfied"])


def test_unpassed_workstream_prerequisite_blocks():
    """H4.1 depends on WS2; while WS2 is not PASSED it must be refused."""
    gates = evaluate_workstream_gates()
    if gates["workstreams"]["WS2"]["status"] == GateStatus.PASSED.value:
        pytest.skip("WS2 has passed; this prerequisite is now satisfied")
    with pytest.raises(PrerequisiteNotSatisfiedError) as exc:
        verify_prerequisites(get_hypothesis("H4.1"))
    assert "WS2" in str(exc.value)


def test_superseded_prerequisite_is_not_satisfied_by_supersession_alone():
    """H3.1 depends on H1.1, which is FAILED and superseded by H1.4.

    Retiring a prerequisite must not satisfy it. Only a successor that has itself PASSED can.
    """
    registry = load_hypothesis_registry()
    h11 = registry.get("H1.1")
    if h11 is None or h11.superseded_by is None:
        pytest.skip("H1.1 is not superseded in this registry state")
    successor = registry.get(h11.superseded_by)
    if successor is not None and successor.status == HypothesisStatus.PASSED:
        pytest.skip("the successor has passed, so the prerequisite is legitimately satisfied")
    with pytest.raises(PrerequisiteNotSatisfiedError) as exc:
        verify_prerequisites(get_hypothesis("H3.1"))
    msg = str(exc.value)
    assert "H1.1" in msg
    assert "supersession does not satisfy a prerequisite" in msg


def test_blocked_run_mentions_what_to_do():
    gates = evaluate_workstream_gates()
    if gates["workstreams"]["WS2"]["status"] == GateStatus.PASSED.value:
        pytest.skip("WS2 has passed")
    with pytest.raises(PrerequisiteNotSatisfiedError) as exc:
        prepare_registered_run("H4.2", verify_hashes=False)
    assert "Run and pass them first" in str(exc.value)


def test_h3_3_dropped_its_spurious_imaging_prerequisite():
    """H3.3 uses only clinical covariates, so it must declare no WS1 dependency."""
    spec = get_hypothesis("H3.3")
    assert spec.prerequisite_hypotheses == []
    assert spec.prerequisite_workstreams == []
    ids = {b.dataset_id for b in spec.dataset_boundaries}
    assert not any("PANNUKE" in i or "WSI" in i for i in ids), (
        "H3.3 must not consume imaging data if it declares no WS1 prerequisite"
    )


def test_h3_2_keeps_its_imaging_prerequisite():
    """H3.2 genuinely consumes imaging features, so its WS1 dependency must remain."""
    spec = get_hypothesis("H3.2")
    assert "WS1" in spec.prerequisite_workstreams


def test_h5_1_requires_all_four_workstreams():
    spec = get_hypothesis("H5.1")
    assert set(spec.prerequisite_workstreams) == {"WS1", "WS2", "WS3", "WS4"}
