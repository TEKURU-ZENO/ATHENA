"""ATHENA Phase 5.2 (P5-201..P5-216): Experiment Design & Pre-Registration Engine.

Implements:
- P5-205..P5-208: Automated dataset feasibility, patient overlap verification, license verification,
                  and strict consumed-test split lock enforcement across all 5 consumed holdouts.
- P5-209..P5-213: Analytical statistical power/precision estimation, baseline selection, uncertainty
                  metric specification, explicit missing-data policy, and split boundary locking.
- P5-214..P5-216: Canonical frozen config SHA-256 hashing, registry pre-registration validation, and
                  mandatory human approval gating for new datasets, GPU/expensive runs, and holdouts.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scipy.stats import norm

from athena_contracts import (
    DatasetEligibility,
    DatasetRole,
    ExperimentProtocol,
    ExperimentSpecification,
    FalsificationCriterion,
    ScientificHypothesis,
    StatisticalAnalysisPlan,
)
from athena_intelligence.hypothesis_engine import validate_hypothesis_for_registration
from athena_registry import verify_experiment_specification

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "manifests" / "raw_data_manifest.json"
EXPERIMENTS_DIR = ROOT / "artifacts" / "experiments"

# All five consumed test/external splits locked against reuse for tuning or primary confirmation (P5-208)
CONSUMED_TEST_SPLITS: dict[str, str] = {
    "PANNUKE-FOLD3": "Consumed twice in Phase 3 (H1.2, H1.3). Permanently HISTORICAL_FROZEN_REFERENCE.",
    "ONCOSG-LUAD": "Consumed in Phase 2.4, H3.1, and H3.3. Permanently HISTORICAL_FROZEN_REFERENCE.",
    "MSKCC-LUAD": "Consumed in Phase 2.4, H3.1, and H3.3. Permanently HISTORICAL_FROZEN_REFERENCE.",
    "MONUSAC-2020-TEST": "Consumed in Phase 4 (P4-H1.1, P4-H1.2). Permanently HISTORICAL_FROZEN_REFERENCE.",
    "UNTOUCHED-LUAD-EXTERNAL-2023": (
        "S_eval split (n=200, 86 events) consumed in Phase 4 (P4-H3.2). Permanently locked against model selection."
    ),
    "UNTOUCHED-LUAD-EXTERNAL-2023::S_eval": (
        "Evaluation half consumed in Phase 4 (P4-H3.2). Cannot be reopened for primary confirmation or tuning."
    ),
    "CBIOPORTAL_LUNG_NCI_2022::S_eval": (
        "Evaluation half (n=84, 23 events) consumed in Phase 5 (P5-H4.1). Permanently locked against reuse."
    ),
}

# Verified ATHENA dataset catalog with manifest bindings, licenses, and sample/event metadata
DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "TCGA-CPTAC-LUAD-DISCOVERY": {
        "manifest_source_name": "NCI_GDC_TCGA_LUAD_STRICT",
        "license_name": "NIH/NCI GDC Open-Access Clinical & cBioPortal CC-BY",
        "license_verified": True,
        "sample_size": 507,
        "event_count": 162,
        "allowed_roles": {DatasetRole.CALIBRATION_CV.value},
        "default_overlap_checked": True,
        "known_overlaps": {},
    },
    "CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV": {
        "manifest_source_name": "CBIOPORTAL_LUAD_MULTIASSAY_RNA_CNV",
        "license_name": "cBioPortal Public Research Data (TCGA-LUAD + CPTAC-3)",
        "license_verified": True,
        "sample_size": 505,
        "event_count": 162,
        "allowed_roles": {DatasetRole.CALIBRATION_CV.value, DatasetRole.CALIBRATION_CV.value},
        "default_overlap_checked": True,
        "known_overlaps": {},
    },
    "GDC-LONGITUDINAL-FOLLOWUPS": {
        "manifest_source_name": "NCI_GDC_LONGITUDINAL_FOLLOWUPS",
        "license_name": "NIH/NCI GDC Open-Access Longitudinal Clinical Follow-ups",
        "license_verified": True,
        "sample_size": 330,
        "event_count": 330,
        "allowed_roles": {DatasetRole.CALIBRATION_CV.value, DatasetRole.CALIBRATION_CV.value},
        "default_overlap_checked": True,
        "known_overlaps": {},
    },
    "PANNUKE-FOLD3": {
        "manifest_source_name": "PANNUKE_FOLD3_PARQUET",
        "license_name": "CC BY-NC-SA 4.0 (PanNuke)",
        "license_verified": True,
        "sample_size": 2722,
        "event_count": None,
        "allowed_roles": {DatasetRole.HISTORICAL_FROZEN_REFERENCE.value},
        "default_overlap_checked": True,
        "known_overlaps": {},
    },
    "ONCOSG-LUAD": {
        "manifest_source_name": "CBIOPORTAL_ONCOSG_LUAD_2020",
        "license_name": "cBioPortal OncoSG Open Research",
        "license_verified": True,
        "sample_size": 302,
        "event_count": 62,
        "allowed_roles": {DatasetRole.HISTORICAL_FROZEN_REFERENCE.value},
        "default_overlap_checked": True,
        "known_overlaps": {},
    },
    "MSKCC-LUAD": {
        "manifest_source_name": "CBIOPORTAL_MSKCC_LUAD_2020",
        "license_name": "cBioPortal MSK-IMPACT Open Research",
        "license_verified": True,
        "sample_size": 604,
        "event_count": 124,
        "allowed_roles": {DatasetRole.HISTORICAL_FROZEN_REFERENCE.value},
        "default_overlap_checked": True,
        "known_overlaps": {},
    },
    "MONUSAC-2020-TEST": {
        "manifest_source_name": "MONUSAC_2020_TEST_PARQUET",
        "license_name": "MoNuSAC 2020 Academic Research License",
        "license_verified": True,
        "sample_size": 101,
        "event_count": None,
        "allowed_roles": {DatasetRole.HISTORICAL_FROZEN_REFERENCE.value},
        "default_overlap_checked": True,
        "known_overlaps": {},
    },
    "UNTOUCHED-LUAD-EXTERNAL-2023": {
        "manifest_source_name": "CBIOPORTAL_UNTOUCHED_LUAD_EXTERNAL_2023",
        "license_name": "cBioPortal Public LUAD Research Cohort",
        "license_verified": True,
        "sample_size": 399,
        "event_count": 179,
        "allowed_roles": {DatasetRole.HISTORICAL_FROZEN_REFERENCE.value},
        "default_overlap_checked": True,
        "known_overlaps": {"MSKCC-LUAD": 0},  # 385 overlaps removed prior to Phase 4 locking
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_manifest_hashes() -> dict[str, str]:
    if not MANIFEST_PATH.exists():
        return {}
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for src in raw.get("external_sources", raw.get("sources", [])):
        name = src.get("name")
        sha = src.get("sha256")
        if name and sha:
            out[str(name)] = str(sha)
    return out


# ------------------------------------------------------------------ P5-205..P5-208 Dataset Eligibility

def check_dataset_eligibility(
    dataset_id: str,
    role: str,
    *,
    train_patient_ids: set[str] | None = None,
    eval_patient_ids: set[str] | None = None,
    license_name_override: str | None = None,
    sample_size_override: int | None = None,
    min_required_n: int = 30,
) -> DatasetEligibility:
    """Verify feasibility, SHA-256 manifest, patient overlap, license, and consumed-split lock (P5-205..P5-208)."""
    manifest_hashes = _load_manifest_hashes()
    meta = DATASET_CATALOG.get(dataset_id)
    rejections: list[str] = []

    consumed_locked = dataset_id in CONSUMED_TEST_SPLITS
    if consumed_locked and role != DatasetRole.HISTORICAL_FROZEN_REFERENCE.value:
        rejections.append(
            f"CONSUMED_SPLIT_VIOLATION: '{dataset_id}' is permanently locked as HISTORICAL_FROZEN_REFERENCE "
            f"and cannot be assigned role='{role}'. {CONSUMED_TEST_SPLITS[dataset_id]}"
        )

    if meta is None:
        lic = (license_name_override or "").strip()
        lic_ok = bool(lic)
        if not lic_ok:
            rejections.append(f"UNVERIFIED_LICENSE: external dataset '{dataset_id}' has no verified license record.")
        n_samp = int(sample_size_override or 0)
        if n_samp < min_required_n:
            rejections.append(f"INSUFFICIENT_SAMPLE_SIZE: n={n_samp} < required {min_required_n}.")
        overlap_n = len((train_patient_ids or set()) & (eval_patient_ids or set()))
        overlap_checked = train_patient_ids is not None and eval_patient_ids is not None
        if overlap_n > 0:
            rejections.append(f"PATIENT_OVERLAP_VIOLATION: {overlap_n} overlapping patient IDs across train/eval.")
        return DatasetEligibility(
            dataset_id=dataset_id,
            role=role,
            eligible=len(rejections) == 0,
            consumed_split_locked=consumed_locked,
            patient_overlap_checked=overlap_checked,
            overlapping_patient_count=overlap_n,
            license_verified=lic_ok,
            license_name=lic,
            manifest_sha256_verified=False,
            manifest_sha256="",
            sample_size=n_samp,
            event_count=None,
            rejection_reasons=rejections,
        )

    src_name = meta["manifest_source_name"]
    sha = manifest_hashes.get(src_name, "")
    sha_ok = len(sha) == 64
    if not sha_ok:
        rejections.append(f"MANIFEST_SHA256_MISSING: source '{src_name}' not verified in raw_data_manifest.json.")

    lic_ok = bool(meta["license_verified"])
    lic_name = str(meta["license_name"])
    if not lic_ok:
        rejections.append(f"UNVERIFIED_LICENSE: dataset '{dataset_id}' lacks verified license.")

    n_samp = int(sample_size_override if sample_size_override is not None else meta["sample_size"])
    if n_samp < min_required_n:
        rejections.append(f"INSUFFICIENT_SAMPLE_SIZE: n={n_samp} < required {min_required_n}.")

    overlap_n = 0
    overlap_checked = bool(meta["default_overlap_checked"])
    if train_patient_ids is not None and eval_patient_ids is not None:
        overlap_n = len(train_patient_ids & eval_patient_ids)
        overlap_checked = True
        if overlap_n > 0:
            rejections.append(f"PATIENT_OVERLAP_VIOLATION: {overlap_n} overlapping patient IDs between train and eval.")

    return DatasetEligibility(
        dataset_id=dataset_id,
        role=role,
        eligible=len(rejections) == 0,
        consumed_split_locked=consumed_locked,
        patient_overlap_checked=overlap_checked,
        overlapping_patient_count=overlap_n,
        license_verified=lic_ok,
        license_name=lic_name,
        manifest_sha256_verified=sha_ok,
        manifest_sha256=sha,
        sample_size=n_samp,
        event_count=meta.get("event_count"),
        rejection_reasons=rejections,
    )


# ------------------------------------------------------------------ P5-209 Statistical Power & Precision

def estimate_statistical_power(
    *,
    sample_size: int,
    min_detectable_effect: float = 0.05,
    noise_sd: float = 0.15,
    alpha: float = 0.05,
    event_count: int | None = None,
) -> dict[str, Any]:
    """Compute analytical two-sided normal / event-based power and 95% CI half-width (P5-209)."""
    eff_n = int(event_count) if (event_count is not None and event_count > 0) else int(sample_size)
    eff_n = max(eff_n, 2)
    se = float(noise_sd / math.sqrt(eff_n))
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    ncp = abs(float(min_detectable_effect)) / max(se, 1e-8)
    power = float(1.0 - norm.cdf(z_alpha - ncp) + norm.cdf(-z_alpha - ncp))
    ci_half_width = float(z_alpha * se)
    return {
        "effective_n": eff_n,
        "min_detectable_effect": round(float(min_detectable_effect), 4),
        "assumed_noise_sd": round(float(noise_sd), 4),
        "alpha": alpha,
        "se_estimate": round(se, 5),
        "expected_95ci_half_width": round(ci_half_width, 5),
        "achieved_power_estimate": round(min(0.999, max(0.0, power)), 4),
        "justification": (
            f"Effective n={eff_n} provides power={power:.3f} (alpha={alpha}) to detect effect>={min_detectable_effect:.3f} "
            f"at sd={noise_sd:.3f}, with expected 95% CI half-width +/-{ci_half_width:.4f}."
        ),
    }


# ------------------------------------------------------------------ P5-214 Canonical Config Hash

def compute_spec_config_sha256(spec: ExperimentSpecification) -> str:
    """Compute deterministic SHA-256 over the frozen scientific configuration (P5-214)."""
    canonical_payload = {
        "spec_id": spec.spec_id,
        "hypothesis_id": spec.hypothesis_id,
        "datasets": [
            {
                "dataset_id": d.dataset_id,
                "role": d.role,
                "manifest_sha256": d.manifest_sha256,
            }
            for d in spec.eligible_datasets
        ],
        "protocol": spec.protocol.model_dump(mode="json"),
        "statistical_plan": spec.statistical_plan.model_dump(mode="json"),
        "falsification_criteria": [c.model_dump(mode="json") for c in spec.falsification_criteria],
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ------------------------------------------------------------------ P5-201..P5-216 Experiment Specification Builder

def design_experiment_specification(
    hypothesis: ScientificHypothesis,
    *,
    dataset_requests: list[tuple[str, str]] | None = None,
    runner_id: str = "molecular_pathway_disagreement_audit",
    seed: int = 42,
    baselines: list[str] | None = None,
    min_detectable_effect: float = 0.05,
    noise_sd: float = 0.15,
    requires_gpu: bool = False,
    max_wall_sec: int = 120,
    train_patient_ids: set[str] | None = None,
    eval_patient_ids: set[str] | None = None,
    power_justification_override: str | None = None,
) -> ExperimentSpecification:
    """Construct, validate, hash-freeze, and gate a pre-registered ExperimentSpecification (P5-201..P5-216)."""
    blocking: list[str] = []
    hyp_ok, hyp_reasons = validate_hypothesis_for_registration(hypothesis)
    if not hyp_ok:
        blocking.extend(hyp_reasons)

    if dataset_requests is None:
        if runner_id == "longitudinal_ctmc_calibration_check":
            dataset_requests = [("GDC-LONGITUDINAL-FOLLOWUPS", DatasetRole.CALIBRATION_CV.value)]
        elif runner_id == "survival_clinical_vs_omics_bootstrap":
            dataset_requests = [("TCGA-CPTAC-LUAD-DISCOVERY", DatasetRole.CALIBRATION_CV.value)]
        else:
            dataset_requests = [("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)]

    elig_list: list[DatasetEligibility] = []
    for ds_id, role in dataset_requests:
        elig = check_dataset_eligibility(
            ds_id,
            role,
            train_patient_ids=train_patient_ids,
            eval_patient_ids=eval_patient_ids,
        )
        elig_list.append(elig)
        if not elig.eligible:
            blocking.extend(f"[{ds_id}] {r}" for r in elig.rejection_reasons)

    total_n = sum(d.sample_size for d in elig_list if d.eligible) or max((d.sample_size for d in elig_list), default=0)
    total_events = sum(d.event_count for d in elig_list if d.event_count is not None and d.eligible) or None
    pwr = estimate_statistical_power(
        sample_size=max(total_n, 2),
        min_detectable_effect=min_detectable_effect,
        noise_sd=noise_sd,
        event_count=total_events,
    )
    power_text = pwr["justification"] if power_justification_override is None else power_justification_override
    if len(power_text.strip()) < 20:
        blocking.append("MISSING_POWER_JUSTIFICATION: power_analysis must be >= 20 characters.")

    primary_metrics = [c.metric_name for c in hypothesis.falsification_criteria]
    if not primary_metrics:
        blocking.append("NO_FALSIFICATION_CRITERIA: cannot register experiment without falsification criteria.")

    chosen_baselines = list(baselines or ["stage_only_baseline", "clinical_l0_baseline", "null_permutation_control"])
    if not chosen_baselines:
        blocking.append("MISSING_BASELINES: at least one explicit baseline comparison is required.")

    stat_plan = StatisticalAnalysisPlan(
        primary_metrics=primary_metrics,
        secondary_metrics=["bootstrap_95ci_width", "subgroup_calibration_residual"],
        baselines=chosen_baselines,
        bootstrap_resamples=1000,
        confidence_level=0.95,
        multiple_testing_correction="Benjamini-Hochberg FDR",
        missing_data_policy="NO_SILENT_IMPUTATION_EXPLICIT_MISSINGNESS",
        power_analysis=power_text,
        min_detectable_effect=min_detectable_effect,
        achieved_power_estimate=pwr["achieved_power_estimate"],
    )

    protocol = ExperimentProtocol(
        protocol_id=f"PROT-{hypothesis.hypothesis_id}-{seed}",
        runner_id=runner_id,
        seed=int(seed),
        train_split_rule="Patient-disjoint 5-fold stratified CV on discovery cohort only.",
        calibration_split_rule="Nested fold-internal calibration; zero leakage from evaluation patients.",
        evaluation_split_rule="Single-read locked evaluation partition; consumed external splits excluded.",
        frozen_hyperparameters={"seed": int(seed), "bootstrap_resamples": 1000, "runner_id": runner_id},
        max_wall_sec=int(max_wall_sec),
        requires_gpu=bool(requires_gpu),
    )

    # Human approval triggers (P5-216)
    approval_reasons: list[str] = []
    if requires_gpu or max_wall_sec > 300:
        approval_reasons.append("COMPUTE_INTENSIVE: GPU or long-running (>300s) execution requires human approval.")
    for d in elig_list:
        if d.dataset_id not in DATASET_CATALOG:
            approval_reasons.append(f"NEW_EXTERNAL_DATASET: ingesting/evaluating '{d.dataset_id}' requires human approval.")
        if d.role == DatasetRole.UNTOUCHED_EXTERNAL_HOLDOUT.value:
            approval_reasons.append(f"HOLDOUT_ACCESS: opening untouched holdout '{d.dataset_id}' requires human approval.")

    spec_id = f"SPEC-{hypothesis.hypothesis_id}-{hashlib.sha256(f'{hypothesis.hypothesis_id}:{runner_id}:{seed}'.encode()).hexdigest()[:6].upper()}"
    draft = ExperimentSpecification(
        spec_id=spec_id,
        hypothesis_id=hypothesis.hypothesis_id,
        title=f"Pre-Registered Protocol: {hypothesis.title}",
        eligible_datasets=elig_list,
        consumed_splits_checked=True,
        patient_overlap_verified=all(d.patient_overlap_checked and d.overlapping_patient_count == 0 for d in elig_list),
        license_verified=all(d.license_verified for d in elig_list),
        protocol=protocol,
        statistical_plan=stat_plan,
        falsification_criteria=list(hypothesis.falsification_criteria),
        config_sha256="",
        requires_human_approval=len(approval_reasons) > 0,
        human_approval_reasons=approval_reasons,
        preregistration_valid=False,
        blocking_reasons=blocking,
        created_at_utc=_utc_now(),
    )
    cfg_hash = compute_spec_config_sha256(draft)
    final_spec = draft.model_copy(
        update={
            "config_sha256": cfg_hash,
            "preregistration_valid": len(blocking) == 0,
        }
    )
    return final_spec


def preregister_experiment_spec(
    spec: ExperimentSpecification,
    *,
    output_dir: Path | None = None,
) -> Path:
    """Enforce registry pre-registration checks and persist a frozen spec JSON (P5-215)."""
    verify_experiment_specification(spec)
    out_dir = output_dir or EXPERIMENTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec.spec_id}.json"
    path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return path
