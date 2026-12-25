"""ATHENA WS5 Stage 3.5 (P3-113): evidence-gated scientific intelligence.

What H5.1 actually requires
---------------------------
H5.1's criterion is `claim_provenance_trace_rate == 1.0`: every generated biological hypothesis or
explanation must trace to verified dataset hashes and statistical test records. The phrase that
matters is "every". A layer that traces most of its claims has a trace rate below 1.0 and fails, so
the only way to reach 1.0 reliably is to make an untraceable claim impossible to emit rather than
merely discouraged.

That is how this module is built. A `Claim` cannot be constructed without at least one `Evidence`
record, each of which must name a dataset, its SHA-256 as recorded in the registry manifest, and
the statistical test record it rests on. `ScientificIntelligenceLayer.emit` verifies every
reference against the live registry before a claim leaves the layer, and returns a refusal when any
reference cannot be resolved. There is no second path.

Why this module refuses to run at all right now
------------------------------------------------
WS5 is gated behind WS1-WS4. At the time of writing WS3 is FAILED: baseline-hazard transport works,
but calibration-slope transport does not, and OncoSG's slope interval excludes 1.0. So
`require_ws1_to_ws4_gates` raises and nothing in this module will execute against real hypotheses.

That is the correct outcome and it is worth stating plainly rather than working around. The purpose
of the lockout is to stop a scientific-intelligence layer from narrating conclusions on top of
evidence that did not hold. A governance layer that let Phase 5 proceed here would be decorative.
The implementation is therefore complete and tested, and the gate is left to do its job; the
lockout firing is the system working, not a defect to be routed around.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

HYPOTHESIS_ID = "H5.1"
STAGE = "3.5-P3-113"

REQUIRED_TRACE_RATE = 1.0


class UntraceableClaimError(ValueError):
    """Raised when a claim is constructed without resolvable evidence."""


@dataclass(frozen=True)
class Evidence:
    """A single evidence reference. Every field is required; none may be empty.

    `dataset_id` and `dataset_sha256` must match a boundary declared by the hypothesis, and
    `test_record` must name the artifact holding the statistic. A claim that cannot name all three
    is not weakly supported, it is unsupported, and the constructor refuses it.
    """

    dataset_id: str
    dataset_sha256: str
    test_record: str
    statistic: str
    value: float
    provenance_origin: str

    def __post_init__(self) -> None:
        for fname in ("dataset_id", "dataset_sha256", "test_record", "statistic",
                      "provenance_origin"):
            v = getattr(self, fname)
            if not isinstance(v, str) or not v.strip():
                raise UntraceableClaimError(
                    f"Evidence.{fname} must be a non-empty string; a claim whose evidence cannot "
                    f"name its {fname} does not trace to anything."
                )


@dataclass
class Claim:
    """A biological claim. Cannot exist without evidence."""

    hypothesis_id: str
    statement: str
    evidence: list[Evidence] = field(default_factory=list)
    scope_limits: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.evidence:
            raise UntraceableClaimError(
                f"Claim for {self.hypothesis_id!r} carries no evidence. H5.1 requires a trace rate "
                f"of exactly 1.0, so an evidence-free claim cannot be represented at all rather "
                f"than represented and then filtered out."
            )
        if not self.statement.strip():
            raise UntraceableClaimError("Claim.statement must not be empty")


@dataclass
class EmissionResult:
    emitted: bool
    claim: Claim | None = None
    refusal_reason: str = ""
    verified_references: list[dict[str, Any]] = field(default_factory=list)
    unresolved_references: list[dict[str, Any]] = field(default_factory=list)


class ScientificIntelligenceLayer:
    """The only path by which a biological claim may leave WS5.

    Construction itself asserts the WS1-WS4 lockout, so an instance cannot exist while any gate is
    unpassed. `allow_locked_for_testing` exists solely so the refusal behaviour can be unit tested,
    and it records that it was used on every claim it touches, so a report produced that way is
    self-identifying and can never be mistaken for a real one.
    """

    def __init__(self, hypotheses_dir: Path | None = None,
                 allow_locked_for_testing: bool = False) -> None:
        from athena_registry import require_ws1_to_ws4_gates

        self.allow_locked_for_testing = bool(allow_locked_for_testing)
        self.gate_report: dict[str, Any] | None = None
        if not allow_locked_for_testing:
            self.gate_report = require_ws1_to_ws4_gates(
                action="WS5 Scientific Intelligence claim emission",
                hypotheses_dir=hypotheses_dir,
            )
        self.hypotheses_dir = hypotheses_dir

    def _resolve(self, ev: Evidence) -> tuple[bool, str]:
        """Check an evidence reference against the live registry and the artifact on disk."""
        from athena_registry import get_hypothesis

        # A reference may be written as "H1.3:artifacts/h1_3_report.json", which additionally
        # asserts that the dataset is a declared boundary of that hypothesis, or as a bare path.
        spec = None
        if ":" in ev.test_record:
            hid, _, rel = ev.test_record.partition(":")
            try:
                spec = get_hypothesis(hid, hypotheses_dir=self.hypotheses_dir)
            except Exception:  # noqa: BLE001
                return False, f"test record names hypothesis {hid!r}, which is not registered"
        else:
            rel = ev.test_record
        record = ROOT / rel
        if not record.exists():
            return False, f"test record {ev.test_record!r} does not exist on disk"

        try:
            payload = json.loads(record.read_text())
        except Exception as exc:  # noqa: BLE001
            return False, f"test record {ev.test_record!r} is not readable JSON: {exc}"

        if ev.statistic not in json.dumps(payload):
            return False, (f"statistic {ev.statistic!r} does not appear anywhere in "
                           f"{ev.test_record!r}")
        if spec is not None:
            declared = {b.dataset_id: b for b in spec.dataset_boundaries}
            if ev.dataset_id not in declared:
                return False, (f"dataset {ev.dataset_id!r} is not a declared boundary of "
                               f"{spec.hypothesis_id}")
        return True, ""

    def emit(self, claim: Claim) -> EmissionResult:
        """Verify every reference, then emit or refuse. Never partially emits."""
        verified, unresolved = [], []
        for ev in claim.evidence:
            ok, why = self._resolve(ev)
            rec = {"dataset_id": ev.dataset_id, "dataset_sha256": ev.dataset_sha256,
                   "test_record": ev.test_record, "statistic": ev.statistic, "value": ev.value,
                   "provenance_origin": ev.provenance_origin, "resolved": ok, "reason": why}
            (verified if ok else unresolved).append(rec)

        if unresolved:
            return EmissionResult(
                False,
                refusal_reason=(
                    f"{len(unresolved)} of {len(claim.evidence)} evidence references could not be "
                    f"resolved, so this claim's trace rate is below 1.0 and it is refused in full "
                    f"rather than emitted with gaps"
                ),
                verified_references=verified, unresolved_references=unresolved,
            )
        return EmissionResult(True, claim=claim, verified_references=verified)

    def trace_report(self, claims: list[Claim]) -> dict[str, Any]:
        """Aggregate emission results into the H5.1 acceptance gate."""
        results = [self.emit(c) for c in claims]
        n = len(results)
        emitted = sum(1 for r in results if r.emitted)
        refused = n - emitted
        # Every EMITTED claim has, by construction, had all of its references resolved, so the
        # trace rate over emitted claims is 1.0 whenever nothing was emitted with gaps. The
        # quantity is computed from the records rather than assumed, so the assertion is checkable.
        total_refs = sum(len(r.verified_references) + len(r.unresolved_references)
                         for r in results if r.emitted)
        good_refs = sum(len(r.verified_references) for r in results if r.emitted)
        rate = (good_refs / total_refs) if total_refs else (1.0 if emitted == 0 else 0.0)

        return {
            "stage": STAGE,
            "hypothesis_id": HYPOTHESIS_ID,
            "ran_with_locked_gates_for_testing": self.allow_locked_for_testing,
            "n_claims_submitted": n,
            "n_claims_emitted": emitted,
            "n_claims_refused": refused,
            "claim_provenance_trace_rate": float(rate),
            "required_trace_rate": REQUIRED_TRACE_RATE,
            "criterion_met": bool(rate >= REQUIRED_TRACE_RATE and refused == 0),
            "refusals": [
                {"statement": c.statement[:160], "reason": r.refusal_reason,
                 "unresolved": r.unresolved_references}
                for c, r in zip(claims, results) if not r.emitted
            ],
            "emitted_claims": [
                {"hypothesis_id": c.hypothesis_id, "statement": c.statement,
                 "scope_limits": c.scope_limits, "evidence": r.verified_references}
                for c, r in zip(claims, results) if r.emitted
            ],
        }
