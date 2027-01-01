"""ATHENA Phase 5.1/5.2 Release, Security & Scientific Execution Hardening Tests (Findings A–J)."""

from __future__ import annotations

import json
from pathlib import Path

from athena_api.main import (
    AssistantQueryRequest,
    query_restricted_research_assistant,
    serve_observatory_ui,
)
from athena_contracts import (
    DatasetRole,
    EvidenceRecord,
    EvidenceSource,
    EvidenceSourceType,
    ExecutionClass,
    LiteratureVerificationTier,
    PermissionMode,
    ProvenanceOrigin,
)
from athena_intelligence.evidence_engine import (
    build_default_evidence_engine,
    reconcile_literature_metadata,
    verify_claim_support_span,
    verify_evidence_source,
)
from athena_intelligence.experiment_designer import compute_spec_config_sha256, design_experiment_specification
from athena_intelligence.falsification_engine import execute_and_falsify, probe_sandbox_escape
from athena_intelligence.hypothesis_engine import generate_hypothesis_from_question
from athena_intelligence.scientific_memory import ScientificMemoryStore

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


def test_finding_b_three_tier_literature_verification_and_mismatch_rejection() -> None:
    """Finding B: Format validity, upstream metadata match, and claim-span verification are strictly distinct."""
    src = EvidenceSource(
        source_id="LIT::TEST",
        source_type=EvidenceSourceType.LITERATURE,
        identifier="10.1038/s41467-017-02391-6",
        sha256_or_version="2018",
        title="Perturbation-response genes reveal signaling footprints in cancer gene expression",
        publication_date="2018",
    )
    fmt_only = verify_evidence_source(src)
    assert fmt_only.verification_tier == LiteratureVerificationTier.IDENTIFIER_FORMAT_VALID

    # Upstream metadata match upgrades to METADATA_MATCHED
    matched = reconcile_literature_metadata(
        fmt_only,
        live_lookup=False,
        upstream_item={
            "pmid": "29295995",
            "doi": "10.1038/s41467-017-02391-6",
            "title": "Perturbation-response genes reveal signaling footprints in cancer gene expression.",
            "pubYear": "2018",
            "journalTitle": "Nature communications",
        },
    )
    assert matched.verified is True
    assert matched.verification_tier == LiteratureVerificationTier.METADATA_MATCHED
    assert matched.upstream_snapshot["title_token_jaccard"] >= 0.90

    # Claim-span verification upgrades to CLAIM_SUPPORT_VERIFIED
    rec = EvidenceRecord(
        record_id="LIT::TESTREC",
        source=matched,
        title=matched.title,
        excerpt="PROGENy perturbation-response genes reveal signaling footprints in cancer gene expression across pathways.",
        provenance_origin=ProvenanceOrigin.OBSERVED_EXTERNAL,
    )
    span_rec = verify_claim_support_span(rec, "PROGENy perturbation-response genes reveal signaling footprints")
    assert span_rec.source.verification_tier == LiteratureVerificationTier.CLAIM_SUPPORT_VERIFIED
    assert len(span_rec.source.claim_evidence_span) > 20

    # Mismatched title for same DOI is downgraded to UNVERIFIED
    mismatched = reconcile_literature_metadata(
        fmt_only,
        live_lookup=False,
        upstream_item={
            "doi": "10.1038/s41467-017-02391-6",
            "title": "Completely Unrelated Astrophysics Paper About Exoplanets",
            "pubYear": "2018",
        },
    )
    assert mismatched.verified is False
    assert mismatched.verification_tier == LiteratureVerificationTier.UNVERIFIED

    # Synced literature corpus carries real upstream snapshots
    lit = json.loads((ARTIFACTS / "evidence" / "literature_corpus.json").read_text(encoding="utf-8"))
    assert lit["n_verified_literature_records"] >= 10
    assert all(
        r["source"]["verification_tier"] in {"METADATA_MATCHED", "CLAIM_SUPPORT_VERIFIED"}
        and bool(r["source"].get("upstream_snapshot"))
        for r in lit["records"]
    )


def test_finding_c_execution_classes_and_observation_corruption_sensitivity(tmp_path: Path) -> None:
    """Finding C: Only raw-data CONFIRMATORY_ANALYSIS can be confirmatory_valid=True; corrupting raw data changes stats."""
    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        retriever=retriever,
        ledger=ledger,
    )

    # 1. DERIVED_ARTIFACT_AUDIT can NEVER emit confirmatory_valid=True
    derived_spec = design_experiment_specification(
        hyp,
        dataset_requests=[("TCGA-CPTAC-LUAD-DISCOVERY", DatasetRole.CALIBRATION_CV.value)],
        runner_id="derived_artifact_summary_audit",
        seed=42,
    )
    _, derived_rep = execute_and_falsify(derived_spec, session_id="DERIVED-TEST", output_dir=tmp_path / "derived")
    assert derived_rep.execution_class == ExecutionClass.DERIVED_ARTIFACT_AUDIT
    assert derived_rep.confirmatory_valid is False
    assert derived_rep.verdict != "PASSED"

    # 2. Real CONFIRMATORY_ANALYSIS computes directly from raw observations
    conf_spec = design_experiment_specification(
        hyp,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        runner_id="molecular_pathway_disagreement_audit",
        seed=42,
    )
    _, clean_rep = execute_and_falsify(conf_spec, session_id="CLEAN-RAW", output_dir=tmp_path / "clean")
    assert clean_rep.execution_class == ExecutionClass.CONFIRMATORY_ANALYSIS
    assert clean_rep.confirmatory_valid is True
    clean_pres = next(o.observed_value for o in clean_rep.criterion_outcomes if o.metric_name == "biological_preservation_rate")

    # 3. Deliberately corrupt raw RNA observations (invert NQO1/STK11/EGFR signal) -> recomputed preservation MUST drop
    raw_mol = json.loads((ROOT / "data" / "raw" / "cbioportal_luad_multiassay_rna_cnv.json").read_text(encoding="utf-8"))
    for blob in raw_mol.get("cohorts", {}).values():
        rna = blob.get("rna_expression", {})
        for sid, gmap in rna.items():
            for g in ("NQO1", "STK11", "EGFR"):
                if g in gmap and gmap[g] is not None:
                    gmap[g] = 10000.0 / (float(gmap[g]) + 1.0)
    corrupt_path = tmp_path / "corrupted_multiassay.json"
    corrupt_path.write_text(json.dumps(raw_mol), encoding="utf-8")

    corrupt_proto = conf_spec.protocol.model_copy(
        update={"frozen_hyperparameters": {**conf_spec.protocol.frozen_hyperparameters, "raw_multiassay_override": str(corrupt_path)}}
    )
    corrupt_spec = conf_spec.model_copy(update={"protocol": corrupt_proto})
    corrupt_spec = corrupt_spec.model_copy(update={"config_sha256": compute_spec_config_sha256(corrupt_spec)})

    _, corrupt_rep = execute_and_falsify(corrupt_spec, session_id="CORRUPT-RAW", output_dir=tmp_path / "corrupt")
    corrupt_pres = next(o.observed_value for o in corrupt_rep.criterion_outcomes if o.metric_name == "biological_preservation_rate")
    assert corrupt_pres is not None and clean_pres is not None
    assert corrupt_pres < clean_pres
    assert corrupt_rep.verdict == "FAILED"


def test_finding_d_adversarial_sandbox_escape_probes_blocked(tmp_path: Path) -> None:
    """Finding D: Subprocess sandbox blocks sockets, subprocess spawns, and writes outside workdir + reports honest scope."""
    for attack in ("network_socket", "subprocess_spawn", "write_protected_path"):
        res = probe_sandbox_escape(attack)
        assert res["blocked"] is True, f"Escape probe '{attack}' was not blocked: {res}"

    retriever, ledger = build_default_evidence_engine()
    _, hyp = generate_hypothesis_from_question(
        "Audit PI3K_AKT_mTOR pathway harmonization biological preservation in LUAD",
        retriever=retriever,
        ledger=ledger,
    )
    spec = design_experiment_specification(
        hyp,
        dataset_requests=[("CBIOPORTAL-LUAD-MULTIASSAY-RNA-CNV", DatasetRole.CALIBRATION_CV.value)],
        runner_id="molecular_pathway_disagreement_audit",
        seed=42,
    )
    rcpt, _ = execute_and_falsify(spec, session_id="SANDBOX-META", use_subprocess_sandbox=True, output_dir=tmp_path)
    meta = rcpt.sandbox_isolation_metadata
    assert meta["isolation_level"] == "PYTHON_SUBPROCESS_RESTRICTED_HOOKS"
    assert meta["container_seccomp_enforced"] is False
    assert meta["suitable_for_untrusted_arbitrary_code"] is False
    assert meta["network_denied"] is True
    assert meta["subprocess_spawn_denied"] is True
    assert meta["filesystem_write_restricted_to_tmpdir"] is True


def test_finding_e_xss_safe_frontend_and_csp_headers() -> None:
    """Finding E: Phase 5 workbench eliminates innerHTML, enforces CSP/security headers, and safely handles XSS strings."""
    resp = serve_observatory_ui()
    csp = resp.headers.get("Content-Security-Policy", "")
    assert "default-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"

    html = resp.body.decode("utf-8")
    wb_start = html.index("async function initPhase5Workbench()")
    wb_js = html[wb_start:]
    assert "innerHTML" not in wb_js
    assert "textContent" in wb_js
    assert "createSafeEl" in wb_js
    assert "RNA expression / driver pathway proxy only" in html

    # Reflected XSS payload passed to assistant query returns safe structured JSON
    xss_payload = "<img src=x onerror=alert(1)><script>alert('xss')</script> PI3K_AKT_mTOR"
    out = query_restricted_research_assistant(
        AssistantQueryRequest(prompt=xss_payload, permission_mode=PermissionMode.READ_ONLY_EXPLORATION.value)
    )
    assert out["status"] in {"ANSWERED_EVIDENCE_GROUNDED", "UNSUPPORTED_INSUFFICIENT_EVIDENCE"}


def test_finding_f_h_i_j_retrieval_benchmark_memory_reconciliation_and_scopes() -> None:
    """Findings F, H, I, J: Retrieval benchmark metrics, unit-norm vectors, exact memory reconciliation & scope guards."""
    bench = json.loads((ARTIFACTS / "evidence" / "p5_retrieval_benchmark.json").read_text(encoding="utf-8"))
    assert bench["indexed_vectors_unit_normalized"] is True
    assert bench["max_unit_norm_error"] < 1e-4
    assert bench["metrics"]["mean_recall_at_5"] >= 0.70
    assert bench["metrics"]["citation_verification_precision"] == 1.0
    assert bench["metrics"]["contradictory_evidence_retrieval_rate"] == 1.0

    # Finding H: memory_ledger.json and p5_exit_verification.json reconcile identically
    mem = ScientificMemoryStore.load()
    mem_integ = mem.verify_memory_integrity()
    exit_ver = json.loads((ARTIFACTS / "falsification" / "p5_exit_verification.json").read_text(encoding="utf-8"))
    assert mem_integ["total_records"] == exit_ver["scientific_memory_integrity"]["total_records"]
    assert mem_integ["negative_results_count"] == exit_ver["scientific_memory_integrity"]["negative_results_count"]
    assert mem_integ["passed_results_count"] == exit_ver["scientific_memory_integrity"]["passed_results_count"]
    assert mem_integ["head_hash"] == exit_ver["scientific_memory_integrity"]["head_hash"]

    # Finding I & J: Sherlock-Lung stays INCONCLUSIVE_UNDERPOWERED; PI3K carries explicit proxy scope
    ext2 = json.loads((ARTIFACTS / "p5_h4_1_second_external_transport_report.json").read_text(encoding="utf-8"))
    assert ext2["verdict"] == "INCONCLUSIVE_UNDERPOWERED"
    pi3k = json.loads((ARTIFACTS / "p5_h2_1_pi3k_pathway_resolution.json").read_text(encoding="utf-8"))
    assert pi3k["provenance_origin"] == "DERIVED_FROM_OBSERVED"
    assert pi3k["biological_measurement_scope"] == "RNA_EXPRESSION_PATHWAY_PROXY_NOT_DIRECT_PHOSPHORYLATION"
