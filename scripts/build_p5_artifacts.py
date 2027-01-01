"""Build and verify persisted Phase 5.1-5.6 artifacts under `artifacts/`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_contracts import DatasetRole, PermissionMode
from athena_intelligence.evidence_engine import build_default_evidence_engine
from athena_intelligence.experiment_designer import design_experiment_specification, preregister_experiment_spec
from athena_intelligence.falsification_engine import execute_and_falsify
from athena_intelligence.hypothesis_engine import (
    generate_hypothesis_from_conflict,
    generate_hypothesis_from_failed_experiment,
    generate_hypothesis_from_question,
    generate_hypothesis_from_residual,
)
from athena_intelligence.scientific_memory import build_default_scientific_memory
from athena_orchestration import ResearchOrchestrator, run_agent_benchmarks
from athena_registry import evaluate_capability_gates, evaluate_workstream_gates


def main() -> None:
    retriever, ledger = build_default_evidence_engine()
    ledger.save()

    memory = build_default_scientific_memory()

    # 1. Sample hypotheses covering all 4 trigger modes (P5.1)
    q1, h1 = generate_hypothesis_from_question(
        "Why does PI3K_AKT_mTOR pathway concordance disagree between ssGSEA and PROGENy after harmonization?",
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    q2, h2 = generate_hypothesis_from_residual(
        "Stage III-IV discrimination drop",
        "Pooled OOF C-index drops substantially inside Stage III-IV LUAD stratum.",
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    q3, h3 = generate_hypothesis_from_conflict(
        ledger.conflicts["CONF::METHOD::PI3K_AKT_mTOR_Pathway"],
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    q4, h4 = generate_hypothesis_from_failed_experiment(
        "H1.3",
        new_distinguishing_mechanism=(
            "Decouple nuclear instance separation from lung-specific stain-invariant phenotype classification "
            "with explicit Dead-class focal supervision on newly curated lung pathology annotations."
        ),
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )

    hyp_dir = ROOT / "artifacts" / "hypotheses"
    hyp_dir.mkdir(parents=True, exist_ok=True)
    hyp_path = hyp_dir / "p5_sample_hypotheses.json"
    hyp_path.write_text(
        json.dumps(
            {
                "stage": "P5.1",
                "hypotheses": [
                    {"question": q.model_dump(mode="json"), "hypothesis": h.model_dump(mode="json")}
                    for q, h in ((q1, h1), (q2, h2), (q3, h3), (q4, h4))
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Sample frozen ExperimentSpecification (P5.2)
    spec_mol = design_experiment_specification(
        h1,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        runner_id="molecular_pathway_disagreement_audit",
        seed=42,
    )
    spec_path = preregister_experiment_spec(spec_mol, output_dir=ROOT / "artifacts" / "experiments")

    # 3. Sandboxed execution & falsification for both a passing molecular audit and a failing survival audit (P5.4)
    rcpt_mol, rep_mol = execute_and_falsify(spec_mol, session_id="P5-BUILD-MOL")
    memory.record_experiment_outcome(hypothesis=h1, spec=spec_mol, receipt=rcpt_mol, report=rep_mol)

    _, h_surv = generate_hypothesis_from_question(
        "Does omics improve LUAD survival C-index beyond clinical baseline?",
        retriever=retriever,
        ledger=ledger,
        memory_records=memory.records,
    )
    spec_surv = design_experiment_specification(
        h_surv,
        dataset_requests=[("TCGA-CPTAC-LUAD-DISCOVERY", DatasetRole.CALIBRATION_CV.value)],
        runner_id="survival_clinical_vs_omics_bootstrap",
        seed=42,
    )
    rcpt_surv, rep_surv = execute_and_falsify(spec_surv, session_id="P5-BUILD-SURV")
    memory.record_experiment_outcome(hypothesis=h_surv, spec=spec_surv, receipt=rcpt_surv, report=rep_surv)

    mem_path = memory.save()
    persisted_memory_integrity = memory.verify_memory_integrity()

    # 4. Orchestrator 12-agent benchmark + deterministic replay using an isolated memory copy
    #    so replay/benchmark runs never desync the persisted memory_ledger.json count (Finding H).
    from athena_intelligence.scientific_memory import ScientificMemoryStore

    isolated_mem = ScientificMemoryStore(records=list(memory.records))
    orch = ResearchOrchestrator(retriever=retriever, ledger=ledger, memory=isolated_mem)
    bench = run_agent_benchmarks(orch)
    sess, _ = orch.run_session(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        permission_mode=PermissionMode.HUMAN_APPROVED_EXECUTION,
        seed=42,
        runner_id="molecular_pathway_disagreement_audit",
        persist=True,
    )
    replay = orch.replay_session(sess)

    # 5. Persist Phase 5 exit verification receipt (P5.6 / P5-H1.1 evidence artifact)
    exit_path = ROOT / "artifacts" / "falsification" / "p5_exit_verification.json"
    exit_path.parent.mkdir(parents=True, exist_ok=True)
    ws_gates = evaluate_workstream_gates()
    cap_gates = evaluate_capability_gates()
    exit_payload = {
        "hypothesis_id": "P5-H1.1",
        "phase": "5.0-5.6-hardened",
        "evidence_ledger_integrity": ledger.verify_integrity(),
        "scientific_memory_integrity": persisted_memory_integrity,
        "sample_spec_path": str(spec_path.relative_to(ROOT)).replace("\\", "/"),
        "molecular_audit_verdict": rep_mol.verdict,
        "survival_audit_verdict": rep_surv.verdict,
        "agent_benchmark": bench,
        "deterministic_replay": replay,
        "global_ws5_unlocked": ws_gates["ws5_unlocked"],
        "global_ws5_gate_status": ws_gates["ws5_gate_status"],
        "active_capabilities_snapshot": cap_gates["active_capabilities"],
        "artifacts": {
            "evidence_ledger": "artifacts/evidence/evidence_ledger.json",
            "scientific_memory": str(mem_path.relative_to(ROOT)).replace("\\", "/"),
            "sample_hypotheses": str(hyp_path.relative_to(ROOT)).replace("\\", "/"),
        },
    }
    exit_path.write_text(json.dumps(exit_payload, indent=2) + "\n", encoding="utf-8")
    # Re-evaluate capability gates now that p5_exit_verification.json is persisted on disk
    exit_payload["active_capabilities_snapshot"] = evaluate_capability_gates()["active_capabilities"]
    exit_path.write_text(json.dumps(exit_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(exit_payload, indent=2))


if __name__ == "__main__":
    main()
