"""ATHENA Phase 5.5 (P5-501..P5-512): Cumulative Scientific Memory & Lineage Store.

Implements:
- P5-501..P5-509: Append-only SHA-256 hash-chained ScientificMemoryStore preserving hypotheses,
                  experiment specs, execution receipts, positive/negative/inconclusive verdicts,
                  consumed dataset/split history, failed architectures & failure diagnoses,
                  identified confounders, model limitations, and cross-experiment lineage.
- P5-510..P5-512: Lineage query interface, governed hypothesis evolution/supersession proposals,
                  and cryptographic memory integrity verification.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from athena_contracts import (
    AgentExecutionReceipt,
    ExperimentSpecification,
    FalsificationReport,
    ProvenanceOrigin,
    ScientificHypothesis,
    ScientificMemoryRecord,
)
from athena_registry import load_hypothesis_registry

ROOT = Path(__file__).resolve().parents[2]
MEMORY_DIR = ROOT / "artifacts" / "scientific_memory"
DEFAULT_MEMORY_PATH = MEMORY_DIR / "memory_ledger.json"

_HISTORICAL_FAILURE_DIAGNOSES: dict[str, dict[str, Any]] = {
    "H1.1": {
        "failed_architecture_or_method": "Classical Macenko/Vahadane stain normalization for cross-stain survival transfer",
        "failure_diagnosis": "Failed pre-registered cross-stain survival transfer threshold (C-index >= 0.60 or delta >= 0.05).",
        "identified_confounders": ["tissue_preparation_DX_BS_TS", "scanner_magnification_uncalibrated_mpp"],
        "consumed_datasets": ["TCGA-LUAD-WSI-224"],
    },
    "H1.2": {
        "failed_architecture_or_method": "TinyNucleiUNet multi-class PanNuke phenotyping",
        "failure_diagnosis": "Locked PanNuke Fold3 mPQ=0.4117 missed target; cross-tile spatial reliability failed.",
        "identified_confounders": ["instance_separation_oversegmentation", "dead_class_rarity"],
        "consumed_datasets": ["PANNUKE-FOLD3"],
    },
    "H1.3": {
        "failed_architecture_or_method": "Expanded-data TinyNucleiUNet (+86% patches)",
        "failure_diagnosis": "Data scaling plateau: Fold3 mPQ=0.4112 vs H1.2 0.4117; bottleneck is architecture/Dead-class not sample count.",
        "identified_confounders": ["instance_separation_bottleneck", "dead_class_imbalance"],
        "consumed_datasets": ["PANNUKE-FOLD3"],
    },
    "H3.3": {
        "failed_architecture_or_method": "Unshrunk baseline-hazard external survival transport",
        "failure_diagnosis": "OncoSG van Houwelingen calibration slope CI [1.284, 2.976] excluded 1.0 despite IBS reduction.",
        "identified_confounders": ["cohort_baseline_event_rate_shift", "small_target_slope_variance"],
        "consumed_datasets": ["ONCOSG-LUAD", "MSKCC-LUAD"],
    },
    "H4.3": {
        "failed_architecture_or_method": "CQL offline RL policy across stability/return/abstention triad",
        "failure_diagnosis": "0/6 settings passed all 3 criteria; stability collapsed toward degenerate MTD policy with negative return margin (-5.42).",
        "identified_confounders": ["simulator_reward_degeneracy", "prior_assumption_sensitivity"],
        "consumed_datasets": ["SIMULATOR-TRAJECTORIES"],
    },
    "P4-H1.1": {
        "failed_architecture_or_method": "HoVerPhenotypeNet multi-class pathology on untouched MoNuSAC-2020-TEST",
        "failure_diagnosis": "Improved over H1.3 (+0.0293 mPQ, p=0.025) but missed pre-registered >+0.03 margin and ECE<=0.05 (ECE=0.1504).",
        "identified_confounders": ["cross_organ_domain_shift", "instance_vs_phenotype_coupling"],
        "consumed_datasets": ["MONUSAC-2020-TEST", "PANNUKE-FOLD3"],
    },
    "P4-H1.2": {
        "failed_architecture_or_method": "SlideGraph spatial descriptors from HoVerPhenotypeNet predictions",
        "failure_diagnosis": "Mean predicted-vs-GT SlideGraph correlation r=0.3191 << 0.60 target; MPP remains uncalibrated PIXEL_SPACE_ONLY.",
        "identified_confounders": ["uncalibrated_mpp_pixel_space", "upstream_phenotype_error_propagation"],
        "consumed_datasets": ["MONUSAC-2020-TEST"],
    },
    "P4-H2.1": {
        "failed_architecture_or_method": "Covariate-conditioned / semi-Markov generalized longitudinal transition models",
        "failure_diagnosis": "NLL 0.9133 vs H2.3 0.9231 (paired p=0.334); complexity did not beat homogeneous H2.3 CTMC.",
        "identified_confounders": ["sparse_categorical_followups", "stage_baseline_dominance"],
        "consumed_datasets": ["GDC-LONGITUDINAL-FOLLOWUPS"],
    },
    "P4-H2.2": {
        "failed_architecture_or_method": "Reduced 2-parameter ODE identifiability & TCIA NBIA longitudinal data audit",
        "failure_diagnosis": "Quarterly dosing aliasing leaves 1/2 identifiable; 0/6 public TCIA lung collections link RECIST diameters with dosing schedules.",
        "identified_confounders": ["data_unavailability_missing_recist_dosing", "treatment_schedule_aliasing"],
        "consumed_datasets": ["TCIA-NBIA-LUNG-AUDIT"],
    },
    "P4-H3.1": {
        "failed_architecture_or_method": "Multi-assay RNA/CNV harmonization + provenance-bearing KG",
        "failure_diagnosis": "PASSED overall (KS 0.9445->0.2039, 0 leaks); residual caveat: PI3K_AKT_mTOR ssGSEA-vs-PROGENy r=-0.255.",
        "identified_confounders": ["pathway_method_sign_divergence"],
        "consumed_datasets": ["CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV"],
    },
    "P4-H3.2": {
        "failed_architecture_or_method": "Protocol A-Shrunk Empirical-Bayes external survival transport",
        "failure_diagnosis": "PASSED on untouched LUAD cohort (n_eval=200, IBS 0.1754 < 0.1988, slope 0.861 CI [0.540, 1.225]); S_eval now consumed.",
        "identified_confounders": ["cohort_baseline_event_rate_shift"],
        "consumed_datasets": ["UNTOUCHED-LUAD-EXTERNAL-2023::S_eval"],
    },
    "P4-H4.1": {
        "failed_architecture_or_method": "Versioned Probabilistic Patient-State Model (Categorical Longitudinal Evidence)",
        "failure_diagnosis": "PASSED sequential verification (117 forecasts, delta NLL -0.3023 p=0.006, 88.89% conformal coverage); categorical only.",
        "identified_confounders": ["no_mechanistic_latent_state"],
        "consumed_datasets": ["GDC-LONGITUDINAL-FOLLOWUPS"],
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_memory_entry_hash(record: ScientificMemoryRecord) -> str:
    payload = record.model_dump(mode="json")
    payload.pop("entry_hash", None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ScientificMemoryStore:
    """Append-only, cryptographically hash-chained cumulative scientific memory store (P5-501..P5-512)."""

    def __init__(self, records: list[ScientificMemoryRecord] | None = None) -> None:
        self.records: list[ScientificMemoryRecord] = []
        for rec in records or []:
            self.records.append(rec)

    def append(self, record: ScientificMemoryRecord) -> ScientificMemoryRecord:
        """Append a record to the hash chain without ever mutating earlier entries."""
        prev_hash = self.records[-1].entry_hash if self.records else "GENESIS"
        stamped = record.model_copy(
            update={
                "prev_hash": prev_hash,
                "created_at_utc": record.created_at_utc or _utc_now(),
            }
        )
        entry_hash = _compute_memory_entry_hash(stamped)
        final_rec = stamped.model_copy(update={"entry_hash": entry_hash})
        self.records.append(final_rec)
        return final_rec

    def record_experiment_outcome(
        self,
        *,
        hypothesis: ScientificHypothesis,
        spec: ExperimentSpecification,
        receipt: AgentExecutionReceipt,
        report: FalsificationReport,
        lineage_parent_ids: list[str] | None = None,
        supersedes_memory_ids: list[str] | None = None,
    ) -> ScientificMemoryRecord:
        """Persist any PASSED, FAILED, or INCONCLUSIVE experiment permanently into memory (P5-501..P5-509)."""
        failed_criteria = [o for o in report.criterion_outcomes if not o.passed]
        failure_diag = (
            "; ".join(f"{o.metric_name}: {o.notes}" for o in failed_criteria)
            if report.verdict != "PASSED"
            else "All pre-registered confirmatory criteria met."
        )
        confounders = sorted({a.confounder_type for a in hypothesis.alternatives if a.confounder_type != "biological_alternative"})
        limitations = list(report.unexpected_exploratory_findings)
        if not report.confirmatory_valid:
            limitations.append("CONFIRMATORY_INVALIDATED: protocol deviation detected.")

        rec = ScientificMemoryRecord(
            memory_id=f"MEM-{report.report_id}",
            hypothesis_id=hypothesis.hypothesis_id,
            question_id=hypothesis.question_id,
            lineage_parent_ids=list(lineage_parent_ids or ([hypothesis.most_similar_hypothesis_id] if hypothesis.most_similar_hypothesis_id else [])),
            supersedes_memory_ids=list(supersedes_memory_ids or []),
            experiment_spec_id=spec.spec_id,
            receipt_id=receipt.receipt_id,
            falsification_report_id=report.report_id,
            verdict=report.verdict,
            consumed_datasets=[f"{d.dataset_id}:{d.role}" for d in spec.eligible_datasets],
            failed_architecture_or_method=spec.protocol.runner_id if report.verdict == "FAILED" else "",
            failure_diagnosis=failure_diag,
            identified_confounders=confounders,
            limitations=limitations,
            key_metrics={
                o.metric_name: {
                    "observed": o.observed_value,
                    "threshold": o.threshold,
                    "passed": o.passed,
                    "p_value": o.p_value,
                }
                for o in report.criterion_outcomes
            },
            provenance_origins=list(report.provenance_origins),
            created_at_utc=_utc_now(),
        )
        return self.append(rec)

    def query_lineage(
        self,
        *,
        hypothesis_id: str | None = None,
        verdict: str | None = None,
        keyword: str | None = None,
        consumed_dataset: str | None = None,
    ) -> list[ScientificMemoryRecord]:
        """Query cumulative scientific memory across positive, negative, and superseded records (P5-510)."""
        out: list[ScientificMemoryRecord] = []
        kw = (keyword or "").strip().lower()
        ds_kw = (consumed_dataset or "").strip().lower()
        for r in self.records:
            if hypothesis_id and r.hypothesis_id != hypothesis_id and hypothesis_id not in r.lineage_parent_ids:
                continue
            if verdict and r.verdict.upper() != verdict.upper():
                continue
            if ds_kw and not any(ds_kw in d.lower() for d in r.consumed_datasets):
                continue
            if kw:
                blob = (
                    f"{r.hypothesis_id} {r.failed_architecture_or_method} {r.failure_diagnosis} "
                    f"{' '.join(r.identified_confounders)} {' '.join(r.limitations)} {' '.join(r.consumed_datasets)}"
                ).lower()
                if kw not in blob:
                    continue
            out.append(r)
        return out

    def propose_hypothesis_evolution(
        self,
        parent_memory_id: str,
        *,
        proposed_new_mechanism: str,
    ) -> dict[str, Any]:
        """Governed hypothesis evolution proposal referencing immutable parent memory (P5-511)."""
        parent = next((r for r in self.records if r.memory_id == parent_memory_id), None)
        if parent is None:
            raise KeyError(f"Parent memory record '{parent_memory_id}' not found.")
        return {
            "proposal_type": "GOVERNED_HYPOTHESIS_EVOLUTION",
            "parent_memory_id": parent.memory_id,
            "parent_hypothesis_id": parent.hypothesis_id,
            "parent_verdict_preserved": parent.verdict,
            "parent_failure_diagnosis": parent.failure_diagnosis,
            "locked_consumed_datasets_inherited": list(parent.consumed_datasets),
            "confounders_to_control": list(parent.identified_confounders),
            "proposed_new_mechanism": proposed_new_mechanism,
            "governance_rule": (
                "Parent verdict remains immutable forever; successor must pre-register fresh criteria "
                "and cannot reuse locked consumed datasets."
            ),
        }

    def verify_memory_integrity(self) -> dict[str, Any]:
        """Verify cryptographic SHA-256 chain continuity across every memory record (P5-512)."""
        expected_prev = "GENESIS"
        broken_indices: list[int] = []
        for idx, rec in enumerate(self.records):
            recomputed = _compute_memory_entry_hash(rec)
            if rec.prev_hash != expected_prev or rec.entry_hash != recomputed:
                broken_indices.append(idx)
            expected_prev = rec.entry_hash
        return {
            "total_records": len(self.records),
            "negative_results_count": sum(1 for r in self.records if r.verdict == "FAILED"),
            "passed_results_count": sum(1 for r in self.records if r.verdict == "PASSED"),
            "inconclusive_or_blocked_count": sum(1 for r in self.records if r.verdict not in {"PASSED", "FAILED"}),
            "hash_chain_valid": len(broken_indices) == 0,
            "broken_indices": broken_indices,
            "head_hash": self.records[-1].entry_hash if self.records else "GENESIS",
        }

    def save(self, path: Path | None = None) -> Path:
        target = path or DEFAULT_MEMORY_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "5.5.0",
            "integrity": self.verify_memory_integrity(),
            "records": [r.model_dump(mode="json") for r in self.records],
        }
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "ScientificMemoryStore":
        target = path or DEFAULT_MEMORY_PATH
        if not target.exists():
            return build_default_scientific_memory()
        raw = json.loads(target.read_text(encoding="utf-8"))
        records = [ScientificMemoryRecord.model_validate(r) for r in raw.get("records", [])]
        return cls(records=records)


def build_default_scientific_memory(hypotheses_dir: Path | None = None) -> ScientificMemoryStore:
    """Seed ScientificMemoryStore from all registered Phase 3 & Phase 4 hypothesis records."""
    store = ScientificMemoryStore()
    registry = load_hypothesis_registry(hypotheses_dir)
    for hid, spec in sorted(registry.items()):
        diag = _HISTORICAL_FAILURE_DIAGNOSES.get(hid, {})
        verdict = spec.status.value
        if verdict == "BLOCKED_MISSING_LONGITUDINAL_DATA":
            verdict = "BLOCKED"
        elif verdict not in {"PASSED", "FAILED", "INCONCLUSIVE", "BLOCKED", "SUPERSEDED"}:
            verdict = "BLOCKED"
        consumed = list(diag.get("consumed_datasets", [b.dataset_id for b in spec.dataset_boundaries]))
        rec = ScientificMemoryRecord(
            memory_id=f"MEM-HIST-{hid}",
            hypothesis_id=hid,
            question_id=f"HIST-{spec.workstream}",
            lineage_parent_ids=list(spec.builds_on or spec.supersedes),
            experiment_spec_id=f"HIST-SPEC-{hid}",
            receipt_id=f"HIST-RCPT-{hid}",
            falsification_report_id=f"HIST-FALS-{hid}",
            verdict=verdict,
            consumed_datasets=consumed,
            failed_architecture_or_method=str(diag.get("failed_architecture_or_method", spec.title if verdict == "FAILED" else "")),
            failure_diagnosis=str(diag.get("failure_diagnosis", spec.failure_interpretation or spec.statement[:180])),
            identified_confounders=list(diag.get("identified_confounders", [])),
            limitations=[spec.failure_interpretation] if spec.failure_interpretation else [],
            provenance_origins=list(spec.expected_provenance_origins or [ProvenanceOrigin.DERIVED_FROM_OBSERVED]),
            created_at_utc="2026-12-31T00:00:00Z",
        )
        store.append(rec)
    return store
