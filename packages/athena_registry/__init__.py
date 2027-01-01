"""ATHENA Governance & Registry Layer (Phase 3.0: P3-002, P3-005, P3-006).

Enforces:
1. Hypothesis pre-registration (`configs/hypotheses/*.yaml`).
2. Immutable SHA-256 manifest verification and external cohort boundary enforcement.
3. Six-class ProvenanceOrigin validation and run manifest versioning.
4. Runtime WS5 Scientific Intelligence lockout until WS1-WS4 prerequisite gates pass.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from athena_contracts import (
    CapabilityGateEvaluation,
    CapabilityGateSpec,
    CapabilityGateStatus,
    DatasetBoundarySpec,
    DatasetRole,
    FailureClass,
    GateEvaluationResult,
    GateStatus,
    HypothesisSpec,
    HypothesisStatus,
    ProvenanceOrigin,
    VersionedRunManifest,
)
from athena_data import ROOT, load_raw_manifest_sha256, verify_full_manifest_integrity

HYPOTHESES_DIR = ROOT / "configs" / "hypotheses"
CAPABILITIES_DIR = ROOT / "configs" / "capabilities"
ARTIFACTS_DIR = ROOT / "artifacts"
RUN_MANIFESTS_DIR = ARTIFACTS_DIR / "run_manifests"
PREREQUISITE_WORKSTREAMS = ("WS1", "WS2", "WS3", "WS4")

# Datasets already evaluated in Phase 2.4 / Phase 3. Phase 4+ hypotheses MUST NEVER
# declare them as untouched holdouts, benchmark test splits, or tunable sets.
CONSUMED_PHASE3_REFERENCE_DATASETS: dict[str, str] = {
    "PANNUKE-FOLD3": (
        "Already read twice in Phase 3 (H1.2, H1.3). Permanently HISTORICAL_FROZEN_REFERENCE in Phase 4+."
    ),
    "ONCOSG-LUAD": (
        "Already evaluated in Phase 2.4, H3.1, and H3.3. Permanently HISTORICAL_FROZEN_REFERENCE in Phase 4+."
    ),
    "MSKCC-LUAD": (
        "Already evaluated in Phase 2.4, H3.1, and H3.3. Permanently HISTORICAL_FROZEN_REFERENCE in Phase 4+."
    ),
}

# Phase 5 consumed-split lock covering all Phase 3 and Phase 4 consumed holdout/test sets (P5-208).
CONSUMED_PHASE5_TEST_SPLITS: dict[str, str] = {
    **CONSUMED_PHASE3_REFERENCE_DATASETS,
    "MONUSAC-2020-TEST": (
        "Already evaluated in Phase 4 (P4-H1.1, P4-H1.2). Permanently HISTORICAL_FROZEN_REFERENCE in Phase 5+."
    ),
    "UNTOUCHED-LUAD-EXTERNAL-2023": (
        "Evaluation half S_eval consumed in Phase 4 (P4-H3.2). Permanently locked against reuse in Phase 5+."
    ),
    "UNTOUCHED-LUAD-EXTERNAL-2023::S_eval": (
        "Evaluation half S_eval consumed in Phase 4 (P4-H3.2). Permanently locked against reuse in Phase 5+."
    ),
    "CBIOPORTAL_LUNG_NCI_2022::S_eval": (
        "Evaluation half S_eval consumed in Phase 5 (P5-H4.1). Permanently locked against reuse."
    ),
}


class GovernanceError(RuntimeError):
    """Base error for Phase 3 scientific governance violations."""


class UnregisteredExperimentError(GovernanceError):
    """Raised when an experiment attempts to execute without a registered hypothesis."""


class DatasetBoundaryViolationError(GovernanceError):
    """Raised on unauthorized hyperparameter tuning on external holdouts or split overlap."""


class ManifestIntegrityError(GovernanceError):
    """Raised when SHA-256 dataset or manifest verification fails."""


class WorkstreamGateLockedError(GovernanceError):
    """Raised when WS5 (Scientific Intelligence) is invoked before WS1-WS4 gates pass."""


class ProvenanceViolationError(GovernanceError):
    """Raised when an unknown provenance origin or non-identifiable biological claim is emitted."""


class CapabilityGateLockedError(GovernanceError):
    """Raised when a capability-gated feature is invoked before its capability gate is ACTIVE."""


class Phase4RegistrationError(GovernanceError):
    """Raised when a Phase 4+ hypothesis omits mandatory pre-registration safeguards."""


def _is_phase4_hypothesis(spec: HypothesisSpec) -> bool:
    return spec.programme_phase >= 4 or spec.hypothesis_id.upper().startswith("P4-")


def verify_phase4_preregistration(spec: HypothesisSpec) -> None:
    """Enforce Phase 4.0 pre-registration requirements (power/precision, locked protocol, failure semantics)."""
    if not _is_phase4_hypothesis(spec):
        return
    missing: list[str] = []
    if spec.uses_new_dataset is None:
        missing.append("uses_new_dataset (must explicitly declare true or false)")
    if len(spec.power_or_precision_justification.strip()) < 20:
        missing.append("power_or_precision_justification (>= 20 chars)")
    if len(spec.locked_evaluation_protocol.strip()) < 20:
        missing.append("locked_evaluation_protocol (>= 20 chars)")
    if len(spec.failure_interpretation.strip()) < 20:
        missing.append("failure_interpretation (>= 20 chars)")
    if missing:
        raise Phase4RegistrationError(
            f"Phase 4 hypothesis '{spec.hypothesis_id}' is missing mandatory pre-registration fields: "
            f"{'; '.join(missing)}."
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def current_git_commit_sha() -> str:
    """Return current git HEAD SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def load_hypothesis_registry(hypotheses_dir: Path | None = None) -> dict[str, HypothesisSpec]:
    """Load and schema-validate every registered hypothesis YAML under `configs/hypotheses/`."""
    target_dir = hypotheses_dir or HYPOTHESES_DIR
    if not target_dir.exists():
        return {}
    registry: dict[str, HypothesisSpec] = {}
    for path in sorted(target_dir.glob("*.y*ml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not raw:
            continue
        spec = HypothesisSpec.model_validate(raw)
        if spec.hypothesis_id in registry:
            raise ValueError(f"Duplicate hypothesis_id '{spec.hypothesis_id}' in {path}")
        registry[spec.hypothesis_id] = spec
    return registry


def get_hypothesis(hypothesis_id: str | None, hypotheses_dir: Path | None = None) -> HypothesisSpec:
    """Resolve a hypothesis ID or raise UnregisteredExperimentError."""
    if not hypothesis_id or not str(hypothesis_id).strip():
        raise UnregisteredExperimentError(
            "Experiment execution blocked: a registered hypothesis_id (e.g. 'H1.1', 'BASELINE-V2.4') is required."
        )
    registry = load_hypothesis_registry(hypotheses_dir)
    if hypothesis_id not in registry:
        known = ", ".join(sorted(registry.keys())) or "none"
        raise UnregisteredExperimentError(
            f"Unregistered hypothesis_id '{hypothesis_id}'. Known registered hypotheses: [{known}]."
        )
    return registry[hypothesis_id]


def validate_provenance_origins(origins: list[ProvenanceOrigin | str]) -> list[ProvenanceOrigin]:
    """Ensure every provenance origin matches one of the six canonical ProvenanceOrigin values."""
    validated: list[ProvenanceOrigin] = []
    for item in origins:
        if isinstance(item, ProvenanceOrigin):
            validated.append(item)
            continue
        try:
            validated.append(ProvenanceOrigin(str(item)))
        except ValueError as exc:
            raise ProvenanceViolationError(f"Invalid ProvenanceOrigin '{item}'.") from exc
    return validated


def verify_dataset_boundaries(
    spec: HypothesisSpec,
    *,
    tuning_datasets: list[str] | None = None,
    evaluation_datasets: list[str] | None = None,
    adaptation_patient_ids: set[str] | None = None,
    evaluation_patient_ids: set[str] | None = None,
    verify_hashes: bool = True,
) -> list[str]:
    """Enforce dataset roles, zero hyperparameter peeking on frozen/untouched holdouts, and SHA-256 hashes."""
    tuning_set = set(tuning_datasets or [])
    eval_set = set(evaluation_datasets or [])
    boundaries_by_id: dict[str, DatasetBoundarySpec] = {b.dataset_id: b for b in spec.dataset_boundaries}

    for ds_id in tuning_set | eval_set:
        if ds_id not in boundaries_by_id:
            raise DatasetBoundaryViolationError(
                f"Dataset '{ds_id}' is not declared in boundaries for hypothesis '{spec.hypothesis_id}'."
            )

    for ds_id in tuning_set:
        b = boundaries_by_id[ds_id]
        if not b.allow_hyperparam_tuning or b.role in {
            DatasetRole.HISTORICAL_FROZEN_REFERENCE,
            DatasetRole.UNTOUCHED_EXTERNAL_HOLDOUT,
            DatasetRole.PRETRAINING_EXTERNAL,
        }:
            raise DatasetBoundaryViolationError(
                f"Boundary violation in '{spec.hypothesis_id}': hyperparameter tuning / model selection "
                f"is prohibited on {b.role.value} dataset '{ds_id}'."
            )

    for b in spec.dataset_boundaries:
        if _is_phase4_hypothesis(spec) and b.dataset_id in CONSUMED_PHASE3_REFERENCE_DATASETS:
            if b.role != DatasetRole.HISTORICAL_FROZEN_REFERENCE or b.allow_hyperparam_tuning:
                raise DatasetBoundaryViolationError(
                    f"Consumed-split lock violation in Phase 4 hypothesis '{spec.hypothesis_id}': "
                    f"'{b.dataset_id}' cannot be declared with role={b.role.value} or allow_hyperparam_tuning="
                    f"{b.allow_hyperparam_tuning}. {CONSUMED_PHASE3_REFERENCE_DATASETS[b.dataset_id]}"
                )
        if b.require_disjoint_adaptation_split and adaptation_patient_ids and evaluation_patient_ids:
            overlap = adaptation_patient_ids & evaluation_patient_ids
            if overlap:
                raise DatasetBoundaryViolationError(
                    f"Disjoint target adaptation split violated for '{b.dataset_id}' "
                    f"in '{spec.hypothesis_id}': {len(overlap)} overlapping patient IDs."
                )

    if verify_hashes:
        manifest_report = verify_full_manifest_integrity()
        if not manifest_report.get("all_verified", False):
            raise ManifestIntegrityError(
                f"Raw manifest or WSI SHA-256 integrity check failed: {manifest_report}"
            )
        source_hashes = {
            s["name"]: s["actual_sha256"]
            for s in manifest_report.get("source_checks", [])
            if s.get("status") == "VERIFIED"
        }
        for b in spec.dataset_boundaries:
            if b.manifest_source_name:
                if b.manifest_source_name not in source_hashes:
                    raise ManifestIntegrityError(
                        f"Manifest source '{b.manifest_source_name}' for '{b.dataset_id}' missing or unverified."
                    )
                if b.expected_sha256 and source_hashes[b.manifest_source_name] != b.expected_sha256:
                    raise ManifestIntegrityError(
                        f"SHA-256 mismatch for '{b.dataset_id}' ({b.manifest_source_name}): "
                        f"expected {b.expected_sha256}, got {source_hashes[b.manifest_source_name]}."
                    )

    return [f"{b.dataset_id}:{b.role.value}" for b in spec.dataset_boundaries]


def _resolve_supersessions(registry: dict[str, HypothesisSpec]) -> dict[str, str]:
    """Return {superseded_id: reason} for hypotheses a registered successor now answers for.

    Supersession is only honoured when it is declared from BOTH sides and both hypotheses sit in
    the same workstream. A one-sided `superseded_by` is ignored, so a failed hypothesis cannot be
    retired by editing its own file: the successor has to exist and claim it.

    What this does NOT do: it does not change the superseded hypothesis's status, erase its
    metrics, or mark it passed. A FAILED hypothesis stays FAILED in the registry forever. It only
    stops that hypothesis from gating its workstream, on the grounds that a declared successor is
    now carrying the objective and must pass its own pre-registered criteria to do so. A successor
    that is itself FAILED, BLOCKED or PENDING gates the workstream exactly as any hypothesis does,
    so supersession can never, by itself, open a gate.
    """
    out: dict[str, str] = {}
    for succ_id, succ in registry.items():
        for old_id in succ.supersedes:
            old = registry.get(old_id)
            if old is None:
                continue
            if old.workstream != succ.workstream:
                continue
            # Reciprocity: the superseded hypothesis must point back at this successor.
            if old.superseded_by != succ_id:
                continue
            out[old_id] = (
                f"Objective carried by successor {succ_id} ({succ.stage}); this hypothesis keeps "
                f"its own recorded status {old.status.value} and no longer gates "
                f"{old.workstream}. {succ.supersession_rationale}".strip()
            )
    return out


def evaluate_workstream_gates(hypotheses_dir: Path | None = None) -> dict[str, Any]:
    """Evaluate aggregate WS1-WS4 gate status and determine whether WS5 is unlocked."""
    registry = load_hypothesis_registry(hypotheses_dir)
    now = _utc_now_iso()
    per_hypothesis: list[GateEvaluationResult] = []
    by_ws: dict[str, list[GateEvaluationResult]] = {ws: [] for ws in (*PREREQUISITE_WORKSTREAMS, "WS5")}

    superseded = _resolve_supersessions(registry)

    for h_id, spec in sorted(registry.items()):
        if spec.workstream not in by_ws:
            continue
        if h_id in superseded:
            g_status = GateStatus.SUPERSEDED
            reason = superseded[h_id]
        elif spec.status == HypothesisStatus.PASSED:
            g_status = GateStatus.PASSED
            reason = "Hypothesis acceptance criteria verified."
        elif spec.status == HypothesisStatus.FAILED:
            g_status = GateStatus.FAILED
            reason = "Hypothesis failed acceptance thresholds."
        elif spec.status == HypothesisStatus.BLOCKED_MISSING_LONGITUDINAL_DATA:
            g_status = GateStatus.BLOCKED
            reason = "Blocked pending longitudinal empirical dataset availability (Stage 3.0D)."
        elif spec.status == HypothesisStatus.GATED_LOCKED:
            g_status = GateStatus.BLOCKED
            reason = "Locked until all prerequisite WS1-WS4 gates pass."
        else:
            g_status = GateStatus.PENDING
            reason = f"Hypothesis status is {spec.status.value}; experimental gate not yet passed."

        res = GateEvaluationResult(
            workstream=spec.workstream,
            hypothesis_id=h_id,
            status=g_status,
            reason=reason,
            checked_at_utc=now,
        )
        per_hypothesis.append(res)
        by_ws[spec.workstream].append(res)

    workstream_summary: dict[str, dict[str, Any]] = {}
    blocking: list[str] = []
    for ws in PREREQUISITE_WORKSTREAMS:
        all_items = by_ws[ws]
        # Superseded hypotheses stay in the report as history but do not gate: a registered
        # successor is carrying their objective and must pass on its own merits.
        items = [i for i in all_items if i.status != GateStatus.SUPERSEDED]
        if not all_items:
            ws_status = GateStatus.PENDING
            blocking.append(f"{ws} (no hypotheses registered)")
        elif not items:
            ws_status = GateStatus.PENDING
            blocking.append(f"{ws} (every hypothesis superseded with no active successor)")
        elif any(i.status == GateStatus.BLOCKED for i in items) and not all(i.status == GateStatus.PASSED for i in items):
            ws_status = GateStatus.BLOCKED
            blocking.extend(f"{ws}:{i.hypothesis_id} ({i.status.value})" for i in items if i.status != GateStatus.PASSED)
        elif any(i.status == GateStatus.FAILED for i in items):
            ws_status = GateStatus.FAILED
            # Report each hypothesis's OWN status. Hardcoding "(FAILED)" here labelled every
            # not-yet-passed sibling as failed the moment one hypothesis in the workstream
            # failed, so an unrun hypothesis was reported as having failed its thresholds.
            blocking.extend(
                f"{ws}:{i.hypothesis_id} ({i.status.value})" for i in items if i.status != GateStatus.PASSED
            )
        elif all(i.status == GateStatus.PASSED for i in items):
            ws_status = GateStatus.PASSED
        else:
            ws_status = GateStatus.PENDING
            blocking.extend(f"{ws}:{i.hypothesis_id} ({i.status.value})" for i in items if i.status != GateStatus.PASSED)

        workstream_summary[ws] = {
            "status": ws_status.value,
            "hypotheses": [i.model_dump(mode="json") for i in all_items],
            "active_hypotheses": [i.hypothesis_id for i in items],
            "superseded_hypotheses": [
                i.hypothesis_id for i in all_items if i.status == GateStatus.SUPERSEDED
            ],
        }

    ws5_unlocked = len(blocking) == 0
    return {
        "checked_at_utc": now,
        "ws5_unlocked": ws5_unlocked,
        "ws5_gate_status": GateStatus.PASSED.value if ws5_unlocked else GateStatus.BLOCKED.value,
        "blocking_gates": blocking,
        "workstreams": workstream_summary,
    }


def require_ws1_to_ws4_gates(action: str = "WS5 Scientific Intelligence", hypotheses_dir: Path | None = None) -> dict[str, Any]:
    """Runtime lockout enforcing that WS5 cannot execute before all WS1-WS4 gates pass."""
    gate_report = evaluate_workstream_gates(hypotheses_dir)
    if not gate_report["ws5_unlocked"]:
        blockers = "; ".join(gate_report["blocking_gates"])
        raise WorkstreamGateLockedError(
            f"{action} is locked by Phase 3.0 scientific governance until all WS1-WS4 gates pass. "
            f"Blocking gates: [{blockers}]."
        )
    return gate_report


class PrerequisiteNotSatisfiedError(RuntimeError):
    """Raised when a hypothesis is run before its declared prerequisites hold."""


def verify_prerequisites(spec: HypothesisSpec, hypotheses_dir: Path | None = None) -> dict[str, Any]:
    """Enforce `prerequisite_hypotheses` and `prerequisite_workstreams`.

    These fields were declared throughout the registry but nothing checked them, so a hypothesis
    could be run and recorded before the work it depends on had passed. A declared prerequisite
    that is never enforced is decoration, and in a governance layer that is worse than no
    declaration at all, because it reads as a guarantee.

    A prerequisite hypothesis counts as satisfied when it PASSED, or when it was superseded and
    the successor that took over its objective has itself PASSED. Supersession alone is never
    enough: retiring a prerequisite cannot satisfy it.
    """
    registry = load_hypothesis_registry(hypotheses_dir)
    superseded = _resolve_supersessions(registry)
    unmet: list[str] = []
    satisfied: list[str] = []

    def _passed_via_chain(hid: str, seen: set[str] | None = None) -> tuple[bool, str]:
        seen = seen or set()
        if hid in seen:
            return False, f"{hid} (supersession cycle)"
        seen.add(hid)
        sp = registry.get(hid)
        if sp is None:
            return False, f"{hid} (not registered)"
        if sp.status == HypothesisStatus.PASSED:
            return True, hid
        if hid in superseded and sp.superseded_by:
            ok, via = _passed_via_chain(sp.superseded_by, seen)
            return ok, (f"{hid} via successor {via}" if ok
                        else f"{hid} (superseded by {sp.superseded_by}, which has not passed)")
        return False, f"{hid} (status {sp.status.value})"

    for hid in spec.prerequisite_hypotheses:
        ok, detail = _passed_via_chain(hid)
        (satisfied if ok else unmet).append(detail)

    gates = evaluate_workstream_gates(hypotheses_dir)
    for ws in spec.prerequisite_workstreams:
        st = gates["workstreams"].get(ws, {}).get("status")
        if st == GateStatus.PASSED.value:
            satisfied.append(f"{ws} (gate PASSED)")
        else:
            unmet.append(f"{ws} (gate {st})")

    if unmet:
        raise PrerequisiteNotSatisfiedError(
            f"Hypothesis '{spec.hypothesis_id}' declares prerequisites that are not satisfied: "
            f"{'; '.join(unmet)}. Run and pass them first; supersession does not satisfy a "
            f"prerequisite by itself."
        )
    return {"satisfied": satisfied, "n_checked": len(satisfied)}


def prepare_registered_run(
    hypothesis_id: str | None,
    *,
    seed: int = 42,
    tuning_datasets: list[str] | None = None,
    evaluation_datasets: list[str] | None = None,
    adaptation_patient_ids: set[str] | None = None,
    evaluation_patient_ids: set[str] | None = None,
    provenance_origins: list[ProvenanceOrigin | str] | None = None,
    model_version: str = "phase3.0-dev",
    parameter_version: str = "v2.4-baseline",
    verify_hashes: bool = True,
    hypotheses_dir: Path | None = None,
    notes: str = "",
) -> tuple[HypothesisSpec, VersionedRunManifest]:
    """Validate hypothesis registration, dataset boundaries, hashes, and WS5 lockout before execution."""
    spec = get_hypothesis(hypothesis_id, hypotheses_dir=hypotheses_dir)
    verify_phase4_preregistration(spec)
    if spec.workstream == "WS5":
        require_ws1_to_ws4_gates(action=f"Experiment '{spec.hypothesis_id}'", hypotheses_dir=hypotheses_dir)
    verify_prerequisites(spec, hypotheses_dir=hypotheses_dir)

    boundaries = verify_dataset_boundaries(
        spec,
        tuning_datasets=tuning_datasets,
        evaluation_datasets=evaluation_datasets,
        adaptation_patient_ids=adaptation_patient_ids,
        evaluation_patient_ids=evaluation_patient_ids,
        verify_hashes=verify_hashes,
    )
    origins = validate_provenance_origins(provenance_origins or spec.expected_provenance_origins)
    gates = evaluate_workstream_gates(hypotheses_dir=hypotheses_dir)
    manifest = VersionedRunManifest(
        run_id=f"RUN-{spec.hypothesis_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}",
        hypothesis_id=spec.hypothesis_id,
        workstream=spec.workstream,
        code_commit_sha=current_git_commit_sha(),
        raw_manifest_sha256=load_raw_manifest_sha256(),
        seed=int(seed),
        timestamp_utc=_utc_now_iso(),
        provenance_origins_used=origins,
        dataset_boundaries_verified=boundaries,
        ws5_gate_status=GateStatus(gates["ws5_gate_status"]),
        model_version=model_version,
        parameter_version=parameter_version,
        status="INITIALIZED",
        notes=notes,
    )
    return spec, manifest


def save_run_manifest(
    manifest: VersionedRunManifest,
    *,
    metrics: dict[str, Any] | None = None,
    status: str = "COMPLETED",
    output_dir: Path | None = None,
) -> Path:
    """Persist a completed versioned run manifest under `artifacts/run_manifests/`."""
    target_dir = output_dir or RUN_MANIFESTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    updated = manifest.model_copy(update={"metrics": metrics or {}, "status": status})
    out_path = target_dir / f"{updated.run_id}.json"
    out_path.write_text(json.dumps(updated.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return out_path


# ------------------------------------------------------------------ Phase 4.0 Capability Gates (P4-003)

def load_capability_registry(capabilities_dir: Path | None = None) -> dict[str, CapabilityGateSpec]:
    """Load and schema-validate every capability gate YAML under `configs/capabilities/`."""
    target_dir = capabilities_dir or CAPABILITIES_DIR
    if not target_dir.exists():
        return {}
    registry: dict[str, CapabilityGateSpec] = {}
    for path in sorted(target_dir.glob("*.y*ml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not raw:
            continue
        spec = CapabilityGateSpec.model_validate(raw)
        if spec.capability_id in registry:
            raise ValueError(f"Duplicate capability_id '{spec.capability_id}' in {path}")
        registry[spec.capability_id] = spec
    return registry


def evaluate_capability_gates(
    capabilities_dir: Path | None = None,
    hypotheses_dir: Path | None = None,
    artifacts_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate capability-specific evidence gates independently of the global WS5 lockout.

    Anti-spoofing rule: a capability YAML cannot self-declare `ACTIVE` unless every required
    hypothesis has PASSED (directly or via passed reciprocal supersession), every required
    workstream gate has PASSED, and every declared evidence artifact exists on disk.
    `SCIENTIFIC_AUTONOMY_ENABLED` additionally remains locked whenever global WS5 is locked.
    """
    cap_registry = load_capability_registry(capabilities_dir)
    hyp_registry = load_hypothesis_registry(hypotheses_dir)
    ws_gates = evaluate_workstream_gates(hypotheses_dir)
    superseded = _resolve_supersessions(hyp_registry)
    root_dir = artifacts_root or ROOT
    now = _utc_now_iso()

    def _hyp_passed(hid: str, seen: set[str] | None = None) -> tuple[bool, HypothesisStatus | None, str]:
        seen = seen or set()
        if hid in seen:
            return False, None, f"{hid} (supersession cycle)"
        seen.add(hid)
        sp = hyp_registry.get(hid)
        if sp is None:
            return False, None, f"{hid} (not registered)"
        if sp.status == HypothesisStatus.PASSED:
            return True, sp.status, f"{hid} (PASSED)"
        if hid in superseded and sp.superseded_by:
            ok, st, via = _hyp_passed(sp.superseded_by, seen)
            return ok, st, f"{hid} -> {via}"
        return False, sp.status, f"{hid} ({sp.status.value})"

    evaluations: dict[str, dict[str, Any]] = {}
    active_ids: list[str] = []
    locked_ids: list[str] = []

    for cap_id, spec in sorted(cap_registry.items()):
        satisfied: list[str] = []
        unmet: list[str] = []
        unmet_statuses: list[HypothesisStatus | None] = []

        for hid in spec.required_hypotheses:
            ok, st, detail = _hyp_passed(hid)
            if ok:
                satisfied.append(detail)
            else:
                unmet.append(detail)
                unmet_statuses.append(st)

        for ws in spec.required_workstreams:
            ws_st = ws_gates["workstreams"].get(ws, {}).get("status")
            if ws_st == GateStatus.PASSED.value:
                satisfied.append(f"{ws} (PASSED)")
            else:
                unmet.append(f"{ws} ({ws_st or 'UNKNOWN'})")

        artifacts_ok: list[str] = []
        artifacts_missing: list[str] = []
        for rel_path in spec.evidence_artifacts:
            if (root_dir / rel_path).exists():
                artifacts_ok.append(rel_path)
            else:
                artifacts_missing.append(rel_path)

        has_requirements = bool(spec.required_hypotheses or spec.required_workstreams)
        ws5_blocks_autonomy = (cap_id == "SCIENTIFIC_AUTONOMY_ENABLED") and (not ws_gates["ws5_unlocked"])

        if (
            spec.declared_status == CapabilityGateStatus.ACTIVE
            and has_requirements
            and not unmet
            and not artifacts_missing
            and not ws5_blocks_autonomy
        ):
            live_status = CapabilityGateStatus.ACTIVE
            is_active = True
            failure_class = FailureClass.NONE
            reason = (
                f"Active under verified evidence ({', '.join(satisfied)}). "
                f"Permitted claims remain bounded by declared scope."
            )
        else:
            is_active = False
            if ws5_blocks_autonomy:
                live_status = CapabilityGateStatus.LOCKED_GLOBAL_WS5
                failure_class = FailureClass.GLOBAL_LOCKOUT
                reason = (
                    f"Locked by global WS5 governance gate; blocking workstreams: "
                    f"[{'; '.join(ws_gates['blocking_gates'])}]."
                )
            elif spec.declared_status != CapabilityGateStatus.ACTIVE:
                live_status = spec.declared_status
                failure_class = spec.failure_class
                unmet_note = f" Unmet requirements: [{'; '.join(unmet)}]." if unmet else ""
                reason = f"{spec.notes.strip() or f'Declared status is {live_status.value}.'}{unmet_note}".strip()
            else:
                # YAML claimed ACTIVE but live evidence/artifacts failed verification -> downgrade cleanly.
                if HypothesisStatus.BLOCKED_MISSING_LONGITUDINAL_DATA in unmet_statuses:
                    live_status = CapabilityGateStatus.UNAVAILABLE_MISSING_DATA
                    failure_class = FailureClass.DATA_UNAVAILABILITY
                elif HypothesisStatus.FAILED in unmet_statuses:
                    live_status = CapabilityGateStatus.LOCKED_SCIENTIFIC_FAILURE
                    failure_class = FailureClass.SCIENTIFIC_FAILURE
                else:
                    live_status = CapabilityGateStatus.LOCKED_PENDING
                    failure_class = FailureClass.NOT_YET_IMPLEMENTED
                problems: list[str] = []
                if not has_requirements:
                    problems.append("no required_hypotheses or required_workstreams declared")
                if unmet:
                    problems.append(f"unmet requirements: {', '.join(unmet)}")
                if artifacts_missing:
                    problems.append(f"missing evidence artifacts: {', '.join(artifacts_missing)}")
                reason = (
                    f"Capability '{cap_id}' declared ACTIVE but refused activation: {'; '.join(problems)}."
                )

        ev = CapabilityGateEvaluation(
            capability_id=cap_id,
            title=spec.title,
            workstream=spec.workstream,
            status=live_status,
            active=is_active,
            failure_class=failure_class,
            reason=reason,
            required_hypotheses_satisfied=satisfied,
            required_hypotheses_unmet=unmet,
            evidence_artifacts_verified=artifacts_ok,
            evidence_artifacts_missing=artifacts_missing,
            permitted_claims=spec.permitted_claims,
            prohibited_claims=spec.prohibited_claims,
            checked_at_utc=now,
        )
        evaluations[cap_id] = ev.model_dump(mode="json")
        (active_ids if is_active else locked_ids).append(cap_id)

    return {
        "checked_at_utc": now,
        "phase": "4.0-capability-gates",
        "global_ws5_unlocked": ws_gates["ws5_unlocked"],
        "global_ws5_gate_status": ws_gates["ws5_gate_status"],
        "active_capabilities": active_ids,
        "locked_capabilities": locked_ids,
        "capabilities": evaluations,
    }


def require_capability(
    capability_id: str,
    *,
    action: str = "",
    capabilities_dir: Path | None = None,
    hypotheses_dir: Path | None = None,
    artifacts_root: Path | None = None,
) -> dict[str, Any]:
    """Enforce that a specific capability gate is ACTIVE before executing a dependent feature."""
    report = evaluate_capability_gates(
        capabilities_dir=capabilities_dir,
        hypotheses_dir=hypotheses_dir,
        artifacts_root=artifacts_root,
    )
    cap = report["capabilities"].get(capability_id)
    if cap is None:
        known = ", ".join(sorted(report["capabilities"].keys())) or "none"
        raise CapabilityGateLockedError(
            f"Unknown capability gate '{capability_id}'. Registered capabilities: [{known}]."
        )
    if not cap["active"]:
        label = action or capability_id
        raise CapabilityGateLockedError(
            f"{label} is blocked by capability gate '{capability_id}' "
            f"(status={cap['status']}, failure_class={cap['failure_class']}): {cap['reason']}"
        )
    return cap


# ------------------------------------------------------------------ Phase 5.2 Experiment Specification Governance (P5-208, P5-215)

def verify_experiment_specification(spec: Any) -> dict[str, Any]:
    """Validate a Phase 5 ExperimentSpecification against consumed-split, power, and falsification rules."""
    if not getattr(spec, "spec_id", "") or not getattr(spec, "hypothesis_id", ""):
        raise UnregisteredExperimentError("ExperimentSpecification must carry non-empty spec_id and hypothesis_id.")
    if not getattr(spec, "falsification_criteria", []):
        raise Phase4RegistrationError(
            f"ExperimentSpecification '{spec.spec_id}' lacks mandatory falsification_criteria."
        )
    stat_plan = getattr(spec, "statistical_plan", None)
    if stat_plan is None or len(str(getattr(stat_plan, "power_analysis", "")).strip()) < 20:
        raise Phase4RegistrationError(
            f"ExperimentSpecification '{spec.spec_id}' is missing a statistical power/precision justification (>= 20 chars)."
        )
    if not getattr(stat_plan, "baselines", []):
        raise Phase4RegistrationError(
            f"ExperimentSpecification '{spec.spec_id}' must declare at least one baseline comparison."
        )
    for ds in getattr(spec, "eligible_datasets", []):
        ds_id = getattr(ds, "dataset_id", "")
        role = getattr(ds, "role", "")
        if ds_id in CONSUMED_PHASE5_TEST_SPLITS and role != DatasetRole.HISTORICAL_FROZEN_REFERENCE.value:
            raise DatasetBoundaryViolationError(
                f"Consumed-split lock violation in '{spec.spec_id}': '{ds_id}' cannot be used with role='{role}'. "
                f"{CONSUMED_PHASE5_TEST_SPLITS[ds_id]}"
            )
        if not getattr(ds, "eligible", False):
            raise DatasetBoundaryViolationError(
                f"Ineligible dataset '{ds_id}' in '{spec.spec_id}': {'; '.join(getattr(ds, 'rejection_reasons', []))}"
            )
    if not getattr(spec, "preregistration_valid", False) or getattr(spec, "blocking_reasons", []):
        raise Phase4RegistrationError(
            f"ExperimentSpecification '{spec.spec_id}' failed pre-registration: "
            f"{'; '.join(getattr(spec, 'blocking_reasons', []))}"
        )
    if len(str(getattr(spec, "config_sha256", ""))) != 64:
        raise ManifestIntegrityError(
            f"ExperimentSpecification '{spec.spec_id}' lacks a valid 64-char frozen config_sha256."
        )
    return {
        "spec_id": spec.spec_id,
        "hypothesis_id": spec.hypothesis_id,
        "config_sha256": spec.config_sha256,
        "verified": True,
    }
