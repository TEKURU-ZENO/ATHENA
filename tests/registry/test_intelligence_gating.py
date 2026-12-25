"""Tests for the WS5 evidence-gated intelligence layer (H5.1).

H5.1 requires a claim provenance trace rate of exactly 1.0. These tests check that an untraceable
claim cannot be represented, let alone emitted, and that the WS5 runtime lockout holds while any
WS1-WS4 gate is unpassed.
"""

from __future__ import annotations

import json

import pytest

from athena_intelligence import (
    Claim,
    Evidence,
    ScientificIntelligenceLayer,
    UntraceableClaimError,
)
from athena_registry import WorkstreamGateLockedError, evaluate_workstream_gates

REAL_RECORD = "H2.3:artifacts/h2_3_longitudinal_report.json"
REAL_DATASET = "GDC-LONGITUDINAL-FOLLOWUPS"
REAL_SHA = "66dfebea962cb553dd2840dfc149e9c0159e0e7010f000a7aad096a5c6cc385f"


def _layer():
    return ScientificIntelligenceLayer(allow_locked_for_testing=True)


def _real_evidence(statistic="heldout_next_state_logloss_ratio_vs_persistence", value=0.6663):
    return Evidence(REAL_DATASET, REAL_SHA, REAL_RECORD, statistic, value, "OBSERVED_EXTERNAL")


# ------------------------------------------------------------------ construction-time refusals

def test_claim_cannot_be_built_without_evidence():
    with pytest.raises(UntraceableClaimError):
        Claim(hypothesis_id="H2.3", statement="A claim with no backing.")


def test_claim_cannot_be_built_with_empty_statement():
    with pytest.raises(UntraceableClaimError):
        Claim("H2.3", "   ", [_real_evidence()])


@pytest.mark.parametrize("field", ["dataset_id", "dataset_sha256", "test_record", "statistic",
                                   "provenance_origin"])
def test_evidence_requires_every_identifying_field(field):
    kw = dict(dataset_id="D", dataset_sha256="S", test_record="artifacts/x.json",
              statistic="stat", value=1.0, provenance_origin="OBSERVED_EXTERNAL")
    kw[field] = ""
    with pytest.raises(UntraceableClaimError):
        Evidence(**kw)


# ------------------------------------------------------------------------------ emission gating

def test_genuine_claim_is_emitted():
    r = _layer().emit(Claim("H2.3", "Transitions beat persistence on held-out patients.",
                            [_real_evidence()]))
    assert r.emitted and r.refusal_reason == ""
    assert len(r.verified_references) == 1


def test_claim_refused_when_test_record_absent():
    ev = Evidence(REAL_DATASET, REAL_SHA, "H2.3:artifacts/no_such_file.json", "x", 1.0,
                  "OBSERVED_EXTERNAL")
    r = _layer().emit(Claim("H2.3", "Fabricated.", [ev]))
    assert not r.emitted
    assert "does not exist" in r.unresolved_references[0]["reason"]


def test_claim_refused_when_statistic_absent_from_record():
    r = _layer().emit(Claim("H2.3", "Invented statistic.",
                            [_real_evidence(statistic="invented_statistic_xyz")]))
    assert not r.emitted
    assert "does not appear" in r.unresolved_references[0]["reason"]


def test_claim_refused_when_dataset_not_a_declared_boundary():
    ev = Evidence("PANNUKE-FOLD3", "abc", REAL_RECORD, "conformal_coverage_abs_error", 0.0032,
                  "OBSERVED_EXTERNAL")
    r = _layer().emit(Claim("H2.3", "Wrong dataset.", [ev]))
    assert not r.emitted
    assert "not a declared boundary" in r.unresolved_references[0]["reason"]


def test_claim_refused_when_hypothesis_not_registered():
    ev = Evidence(REAL_DATASET, REAL_SHA, "H9.9:artifacts/h2_3_longitudinal_report.json",
                  "x", 1.0, "OBSERVED_EXTERNAL")
    r = _layer().emit(Claim("H9.9", "Unregistered hypothesis.", [ev]))
    assert not r.emitted
    assert "not registered" in r.unresolved_references[0]["reason"]


def test_mixed_evidence_claim_is_refused_in_full_not_partially():
    """A claim with one good and one bad reference must not be emitted with the bad one dropped."""
    good = _real_evidence()
    bad = Evidence(REAL_DATASET, REAL_SHA, "H2.3:artifacts/missing.json", "y", 1.0,
                   "OBSERVED_EXTERNAL")
    r = _layer().emit(Claim("H2.3", "Half-supported.", [good, bad]))
    assert not r.emitted
    assert r.claim is None
    assert len(r.verified_references) == 1 and len(r.unresolved_references) == 1


def test_trace_report_counts_and_rate():
    bad = Evidence(REAL_DATASET, REAL_SHA, "H2.3:artifacts/missing.json", "y", 1.0,
                   "OBSERVED_EXTERNAL")
    r = _layer().trace_report([
        Claim("H2.3", "Good one.", [_real_evidence()]),
        Claim("H2.3", "Bad one.", [bad]),
    ])
    assert r["n_claims_submitted"] == 2
    assert r["n_claims_emitted"] == 1
    assert r["n_claims_refused"] == 1
    # Every reference of every EMITTED claim resolved, so the rate over emitted claims is 1.0.
    assert r["claim_provenance_trace_rate"] == pytest.approx(1.0)
    # But a refusal means something untraceable was attempted, so the gate is not met.
    assert r["criterion_met"] is False


def test_trace_report_marks_testing_mode():
    """A report produced with the lockout bypassed must say so and never pass for a real one."""
    r = _layer().trace_report([Claim("H2.3", "Good one.", [_real_evidence()])])
    assert r["ran_with_locked_gates_for_testing"] is True


def test_all_good_claims_meet_the_criterion():
    r = _layer().trace_report([
        Claim("H2.3", "One.", [_real_evidence()]),
        Claim("H2.3", "Two.", [_real_evidence(statistic="conformal_coverage_abs_error",
                                              value=0.0032)]),
    ])
    assert r["n_claims_refused"] == 0
    assert r["criterion_met"] is True


# -------------------------------------------------------------------------------- WS5 lockout

def test_ws5_layer_refuses_construction_while_gates_locked():
    gates = evaluate_workstream_gates()
    if gates["ws5_unlocked"]:
        pytest.skip("WS1-WS4 all pass; the lockout is not currently engaged")
    with pytest.raises(WorkstreamGateLockedError):
        ScientificIntelligenceLayer()


def test_lockout_names_the_blocking_gates():
    gates = evaluate_workstream_gates()
    if gates["ws5_unlocked"]:
        pytest.skip("WS1-WS4 all pass")
    with pytest.raises(WorkstreamGateLockedError) as exc:
        ScientificIntelligenceLayer()
    assert "Blocking gates" in str(exc.value)
    assert gates["blocking_gates"], "a locked gate report must name at least one blocker"
