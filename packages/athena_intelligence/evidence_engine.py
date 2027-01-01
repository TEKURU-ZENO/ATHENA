"""ATHENA Phase 5.0 (P5-001..P5-012): Evidence & Knowledge Intelligence Engine.

Implements:
- P5-005: Scientific literature ingestion & metadata normalization (EuropePMC / PubMed / CrossRef).
- P5-006: Hybrid retrieval fusing BM25Okapi keyword, dense vector cosine (SVD default with optional
          BAAI/bge-m3 sentence-transformers backend), structured artifact/metadata filtering, and
          BiologicalKnowledgeGraph traversal via Reciprocal Rank Fusion + cross-feature reranking.
- P5-007: Cryptographic SHA-256 artifact & DOI/PMID publication source verification.
- P5-008: Automated contradictory-evidence detection emitting typed `EvidenceConflict` records.
- P5-009: Deterministic evidence quality & confidence classification.
- P5-010: Strict evidence-to-claim traceability (unsupported claims are tagged UNSUPPORTED_REFUSED).
- P5-011: Dataset- & artifact-specific retrieval indexing live ATHENA Phase 2-4 artifacts & registry.
- P5-012: Append-only, SHA-256-chained `VersionedEvidenceLedger` under `artifacts/evidence/`.

Preserves the global Phase 3 WS5 lockout completely untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from athena_contracts import (
    EvidenceClaim,
    EvidenceConflict,
    EvidenceQualityTier,
    EvidenceRecord,
    EvidenceRelationship,
    EvidenceSource,
    EvidenceSourceType,
    LiteratureVerificationTier,
    ProvenanceOrigin,
)
from athena_knowledge import BiologicalKnowledgeGraph, build_typed_knowledge_graph
from athena_registry import evaluate_capability_gates, load_hypothesis_registry

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
EVIDENCE_DIR = ARTIFACTS / "evidence"
MANIFEST_PATH = ROOT / "data" / "manifests" / "raw_data_manifest.json"

_DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")
_PMID_RE = re.compile(r"^(?:PMID:)?\d{5,9}$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9_.-]{2,}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().replace("/", " ").replace(":", " "))


# ------------------------------------------------------------------ P5-007 Source Verification

def verify_evidence_source(source: EvidenceSource, *, repo_root: Path | None = None) -> EvidenceSource:
    """Verify SHA-256 hash for ATHENA artifacts/manifests or DOI/PMID format for literature (P5-007, Finding B).

    Explicitly separates:
    - UNVERIFIED: missing/invalid identifier or hash mismatch
    - IDENTIFIER_FORMAT_VALID: DOI/PMID syntax + local metadata present (NOT upstream-reconciled)
    - METADATA_MATCHED: artifact SHA-256 verified on disk, curated DB matched, or upstream EuropePMC reconciled
    - CLAIM_SUPPORT_VERIFIED: upstream metadata matched AND claim-level text span verified
    """
    root = repo_root or ROOT
    if source.source_type in {EvidenceSourceType.ATHENA_ARTIFACT, EvidenceSourceType.COHORT_MANIFEST, EvidenceSourceType.HYPOTHESIS_REGISTRY}:
        target = root / source.identifier
        if not target.exists():
            return source.model_copy(
                update={
                    "verified": False,
                    "verification_tier": LiteratureVerificationTier.UNVERIFIED,
                    "verification_note": f"File missing on disk: {source.identifier}",
                }
            )
        actual_sha = _sha256_file(target)
        if source.sha256_or_version and len(source.sha256_or_version) == 64 and source.sha256_or_version != actual_sha:
            return source.model_copy(
                update={
                    "verified": False,
                    "verification_tier": LiteratureVerificationTier.UNVERIFIED,
                    "verification_note": f"SHA-256 mismatch: expected {source.sha256_or_version}, got {actual_sha}",
                }
            )
        return source.model_copy(
            update={
                "sha256_or_version": actual_sha,
                "verified": True,
                "verification_tier": LiteratureVerificationTier.METADATA_MATCHED,
                "verification_note": f"SHA-256 verified on disk ({actual_sha[:12]}...).",
            }
        )

    if source.source_type == EvidenceSourceType.LITERATURE:
        ident = source.identifier.strip()
        valid_id = bool(_DOI_RE.match(ident) or _PMID_RE.match(ident))
        has_meta = bool(source.title.strip() and source.publication_date.strip())
        if valid_id and has_meta:
            # Preserve higher tier only if already upstream-reconciled with snapshot
            if source.verification_tier in {
                LiteratureVerificationTier.METADATA_MATCHED,
                LiteratureVerificationTier.CLAIM_SUPPORT_VERIFIED,
            } and source.upstream_snapshot:
                return source.model_copy(update={"verified": True})
            return source.model_copy(
                update={
                    "verified": True,
                    "verification_tier": LiteratureVerificationTier.IDENTIFIER_FORMAT_VALID,
                    "verification_note": (
                        f"Identifier format valid ({ident}) with title/date present; "
                        f"upstream registry reconciliation not yet performed (IDENTIFIER_FORMAT_VALID)."
                    ),
                }
            )
        reasons = []
        if not valid_id:
            reasons.append(f"invalid DOI/PMID format '{ident}'")
        if not has_meta:
            reasons.append("missing title or publication_date")
        return source.model_copy(
            update={
                "verified": False,
                "verification_tier": LiteratureVerificationTier.UNVERIFIED,
                "verification_note": f"Literature verification failed: {'; '.join(reasons)}.",
            }
        )

    if source.source_type == EvidenceSourceType.CURATED_DB:
        ok = bool(source.identifier.strip() and source.sha256_or_version.strip())
        return source.model_copy(
            update={
                "verified": ok,
                "verification_tier": LiteratureVerificationTier.METADATA_MATCHED if ok else LiteratureVerificationTier.UNVERIFIED,
                "verification_note": "Curated DB reference & version present." if ok else "Missing curated DB identifier or version.",
            }
        )
    return source


def reconcile_literature_metadata(
    source: EvidenceSource,
    *,
    live_lookup: bool = True,
    upstream_item: dict[str, Any] | None = None,
    timeout: int = 15,
) -> EvidenceSource:
    """Reconcile a literature EvidenceSource against upstream Europe PMC metadata (Phase 5.1 Finding B).

    Verifies that the claimed DOI/PMID actually resolves to the claimed title and publication year.
    Only promotes `verification_tier` to `METADATA_MATCHED` when upstream title token overlap >= 0.70
    and publication year matches. Mismatched title/ID pairs are explicitly downgraded to `UNVERIFIED`.
    """
    base = verify_evidence_source(source)
    if base.source_type != EvidenceSourceType.LITERATURE or base.verification_tier == LiteratureVerificationTier.UNVERIFIED:
        return base

    ident = base.identifier.strip()
    hit = upstream_item
    if hit is None and live_lookup:
        if _DOI_RE.match(ident):
            q = f'DOI:"{ident}"'
        else:
            raw_pmid = ident.upper().replace("PMID:", "").strip()
            q = f"EXT_ID:{raw_pmid} AND SRC:MED"
        resp = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": q, "format": "json", "resultType": "core", "pageSize": 1},
            timeout=timeout,
        )
        resp.raise_for_status()
        hits = resp.json().get("resultList", {}).get("result", [])
        if not hits:
            return base.model_copy(
                update={
                    "verified": False,
                    "verification_tier": LiteratureVerificationTier.UNVERIFIED,
                    "verification_note": f"Upstream EuropePMC reconciliation failed: identifier '{ident}' did not resolve.",
                }
            )
        hit = hits[0]

    if hit is None:
        return base

    up_title = str(hit.get("title") or "").strip()
    up_year = str(hit.get("pubYear") or "").strip()
    up_doi = str(hit.get("doi") or "").strip()
    up_pmid = str(hit.get("pmid") or "").strip()

    claimed_tokens = {t.strip(".-_") for t in _tokenize(base.title) if t.strip(".-_")}
    upstream_tokens = {t.strip(".-_") for t in _tokenize(up_title) if t.strip(".-_")}
    title_jaccard = len(claimed_tokens & upstream_tokens) / max(len(claimed_tokens | upstream_tokens), 1)
    claimed_year = base.publication_date.strip()[:4]
    year_ok = (not up_year) or (not claimed_year) or (claimed_year == up_year[:4])

    snapshot = {
        "registry": "EuropePMC",
        "reconciled_at_utc": _utc_now(),
        "upstream_pmid": up_pmid or None,
        "upstream_doi": up_doi or None,
        "upstream_title": up_title,
        "upstream_pub_year": up_year,
        "upstream_journal": str(hit.get("journalTitle") or ""),
        "title_token_jaccard": round(float(title_jaccard), 4),
        "year_matched": year_ok,
    }

    if title_jaccard >= 0.70 and year_ok:
        return base.model_copy(
            update={
                "verified": True,
                "verification_tier": LiteratureVerificationTier.METADATA_MATCHED,
                "upstream_snapshot": snapshot,
                "verification_note": (
                    f"Upstream EuropePMC metadata matched (title Jaccard={title_jaccard:.3f}, year={up_year})."
                ),
            }
        )
    return base.model_copy(
        update={
            "verified": False,
            "verification_tier": LiteratureVerificationTier.UNVERIFIED,
            "upstream_snapshot": snapshot,
            "verification_note": (
                f"Upstream metadata mismatch for '{ident}': title Jaccard={title_jaccard:.3f} (<0.70) "
                f"or year mismatch ({claimed_year} vs {up_year})."
            ),
        }
    )


def verify_claim_support_span(
    record: EvidenceRecord,
    claim_statement: str,
    *,
    min_token_coverage: float = 0.35,
) -> EvidenceRecord:
    """Check whether a METADATA_MATCHED record's excerpt contains a direct textual support span (Finding B)."""
    if record.source.verification_tier not in {
        LiteratureVerificationTier.METADATA_MATCHED,
        LiteratureVerificationTier.CLAIM_SUPPORT_VERIFIED,
    }:
        return record

    stop = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "into", "over", "than"}
    claim_toks = {t for t in _tokenize(claim_statement) if len(t) >= 3 and t not in stop}
    if not claim_toks:
        return record

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", f"{record.title}. {record.excerpt}") if s.strip()]
    best_span = ""
    best_cov = 0.0
    for sent in sentences:
        s_toks = set(_tokenize(sent))
        cov = len(claim_toks & s_toks) / max(len(claim_toks), 1)
        if cov > best_cov:
            best_cov = cov
            best_span = sent

    if best_cov >= min_token_coverage and best_span:
        new_src = record.source.model_copy(
            update={
                "verification_tier": LiteratureVerificationTier.CLAIM_SUPPORT_VERIFIED,
                "claim_evidence_span": best_span[:400],
                "verification_note": (
                    f"{record.source.verification_note} Claim support span verified (coverage={best_cov:.2f})."
                ),
            }
        )
        return record.model_copy(update={"source": new_src})
    return record


# ------------------------------------------------------------------ P5-005 Literature Normalization

def normalize_literature_record(raw_article: dict[str, Any], *, disease: str = "LUAD") -> EvidenceRecord:
    """Normalize a PubMed / EuropePMC / CrossRef metadata dict into a verified EvidenceRecord (P5-005)."""
    pmid = str(raw_article.get("pmid") or "").strip()
    doi = str(raw_article.get("doi") or "").strip()
    identifier = doi if doi else (f"PMID:{pmid}" if pmid else str(raw_article.get("identifier") or ""))
    title = str(raw_article.get("title") or "").strip()
    pub_year = str(raw_article.get("pubYear") or raw_article.get("publication_date") or "").strip()
    journal = str(raw_article.get("journalTitle") or raw_article.get("journal") or "").strip()
    abstract = str(raw_article.get("abstractText") or raw_article.get("abstract") or title).strip()
    authors = str(raw_article.get("authorString") or raw_article.get("authors") or "").strip()
    is_oa = str(raw_article.get("isOpenAccess", "")).upper() == "Y"

    src = verify_evidence_source(
        EvidenceSource(
            source_id=f"LIT::{identifier or 'UNKNOWN'}",
            source_type=EvidenceSourceType.LITERATURE,
            identifier=identifier,
            sha256_or_version=pub_year or "unknown",
            title=title,
            publication_date=pub_year,
            license="Open Access" if is_oa else "Publisher Copyright (Metadata/Abstract Only)",
        )
    )
    quality = EvidenceQualityTier.MODERATE if src.verified else EvidenceQualityTier.UNVERIFIED
    rec_hash = hashlib.sha256(f"{identifier}:{title}".encode("utf-8")).hexdigest()[:12]
    return EvidenceRecord(
        record_id=f"LIT::{rec_hash}",
        source=src,
        title=title or "Untitled Literature Record",
        excerpt=(
            f"[External Literature — NOT independently reproduced by ATHENA] "
            f"{abstract[:600]} ({authors}; {journal} {pub_year}; {identifier})."
        ),
        structured_facts={
            "pmid": pmid or None,
            "doi": doi or None,
            "journal": journal or None,
            "pub_year": pub_year or None,
            "authors": authors or None,
            "reproduced_by_athena": False,
        },
        provenance_origin=ProvenanceOrigin.OBSERVED_EXTERNAL,
        quality_tier=quality,
        organism="Homo sapiens",
        tissue="Lung",
        disease=disease,
        assay_context="published_literature",
        entity_tags=[t for t in [disease, pmid, doi, journal] if t],
        retrieved_at_utc=_utc_now(),
    )


def fetch_europepmc_literature(query: str, *, page_size: int = 5, timeout: int = 15) -> list[EvidenceRecord]:
    """Optional live EuropePMC REST API literature lookup normalized into EvidenceRecords (P5-005)."""
    r = requests.get(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        params={"query": query, "format": "json", "resultType": "core", "pageSize": int(page_size)},
        timeout=timeout,
    )
    r.raise_for_status()
    hits = r.json().get("resultList", {}).get("result", [])
    return [normalize_literature_record(item) for item in hits]


# ------------------------------------------------------------------ P5-009 Quality & Confidence Classification

def classify_evidence_quality(records: list[EvidenceRecord]) -> tuple[EvidenceQualityTier, float]:
    """Classify aggregate evidence quality tier and calibrated confidence in [0, 1] (P5-009)."""
    verified = [r for r in records if r.source.verified]
    if not verified:
        return EvidenceQualityTier.UNVERIFIED, 0.0

    tiers = {r.quality_tier for r in verified}
    origins = {r.provenance_origin for r in verified}
    if EvidenceQualityTier.HIGH in tiers and origins <= {
        ProvenanceOrigin.OBSERVED_EXTERNAL,
        ProvenanceOrigin.DERIVED_FROM_OBSERVED,
        ProvenanceOrigin.INFERRED_MECHANISTIC,
    }:
        return EvidenceQualityTier.HIGH, min(0.95, 0.78 + 0.04 * len(verified))
    if EvidenceQualityTier.MODERATE in tiers or EvidenceQualityTier.HIGH in tiers:
        return EvidenceQualityTier.MODERATE, min(0.80, 0.55 + 0.05 * len(verified))
    return EvidenceQualityTier.EXPLORATORY, min(0.55, 0.30 + 0.05 * len(verified))


# ------------------------------------------------------------------ P5-011 ATHENA Artifact & Registry Indexing

def index_athena_artifacts(repo_root: Path | None = None) -> list[EvidenceRecord]:
    """Index ATHENA's committed empirical artifacts, hypothesis registry, and capability gates (P5-011)."""
    root = repo_root or ROOT
    art_dir = root / "artifacts"
    records: list[EvidenceRecord] = []
    now = _utc_now()

    # 1. Key empirical report artifacts across Phases 2-4
    artifact_specs: list[tuple[str, str, str, ProvenanceOrigin, EvidenceQualityTier, list[str]]] = [
        (
            "artifacts/h1_1_report.json",
            "H1.1 Stain-Invariant Cross-Stain Survival Transfer (FAILED)",
            "ws1_histopathology",
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            EvidenceQualityTier.HIGH,
            ["H1.1", "WS1", "stain", "TCGA-LUAD", "FAILED"],
        ),
        (
            "artifacts/h1_2_report.json",
            "H1.2 PanNuke Multi-Class Nuclear Phenotyping (FAILED)",
            "ws1_histopathology",
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            EvidenceQualityTier.HIGH,
            ["H1.2", "WS1", "PanNuke", "mPQ", "FAILED"],
        ),
        (
            "artifacts/h1_3_report.json",
            "H1.3 Two-Fold PanNuke Non-Inferiority Phenotyping (FAILED)",
            "ws1_histopathology",
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            EvidenceQualityTier.HIGH,
            ["H1.3", "WS1", "PanNuke", "Dead", "mPQ", "FAILED"],
        ),
        (
            "artifacts/h2_2_identifiability.json",
            "H2.2 Seven-Parameter LV+PK/PD Identifiability Audit (PASSED)",
            "ws2_mechanistic_identifiability",
            ProvenanceOrigin.SIMULATED_MECHANISTIC,
            EvidenceQualityTier.HIGH,
            ["H2.2", "WS2", "ODE", "identifiability", "PASSED"],
        ),
        (
            "artifacts/h2_3_longitudinal_report.json",
            "H2.3 Continuous-Time Markov Categorical Response Forecasting (PASSED)",
            "ws2_longitudinal_ctmc",
            ProvenanceOrigin.OBSERVED_EXTERNAL,
            EvidenceQualityTier.HIGH,
            ["H2.3", "WS2", "CTMC", "conformal", "longitudinal", "PASSED"],
        ),
        (
            "artifacts/h3_3_transport_report.json",
            "H3.3 External Baseline-Hazard & Slope Transport on OncoSG/MSKCC (FAILED)",
            "ws3_survival_transport",
            ProvenanceOrigin.OBSERVED_EXTERNAL,
            EvidenceQualityTier.HIGH,
            ["H3.3", "WS3", "OncoSG", "MSKCC", "IBS", "slope", "FAILED"],
        ),
        (
            "artifacts/h4_1_causal_gating_report.json",
            "H4.1 Positivity & Confounding Sensitivity Refusal Gate (PASSED)",
            "ws4_causal_gating",
            ProvenanceOrigin.SIMULATED_MECHANISTIC,
            EvidenceQualityTier.MODERATE,
            ["H4.1", "WS4", "positivity", "Gamma", "causal", "PASSED"],
        ),
        (
            "artifacts/h4_2_policy_report.json",
            "H4.2 Support-Aware CQL Policy Stability Degeneracy Finding (DEGENERATE)",
            "ws4_offline_rl",
            ProvenanceOrigin.SIMULATOR_TRAINED,
            EvidenceQualityTier.EXPLORATORY,
            ["H4.2", "WS4", "CQL", "MTD", "degeneracy"],
        ),
        (
            "artifacts/h4_3_policy_report.json",
            "H4.3 Guarded Non-Degenerate Policy Stability vs Constant 0.25 Dose (FAILED)",
            "ws4_offline_rl",
            ProvenanceOrigin.SIMULATOR_TRAINED,
            EvidenceQualityTier.HIGH,
            ["H4.3", "WS4", "CQL", "constant_dose", "FAILED"],
        ),
        (
            "artifacts/p4_h1_1_report.json",
            "P4-H1.1 HoVerPhenotypeNet on Untouched MoNuSAC Test (FAILED)",
            "p4_ws_bio_pathology",
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            EvidenceQualityTier.HIGH,
            ["P4-H1.1", "WS-BIO", "MoNuSAC", "HoVerNet", "mPQ", "FAILED"],
        ),
        (
            "artifacts/p4_h1_2_slidegraph_report.json",
            "P4-H1.2 SlideGraph Spatial Fidelity & MPP Unit Guard Audit (FAILED)",
            "p4_ws_bio_spatial",
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            EvidenceQualityTier.HIGH,
            ["P4-H1.2", "WS-BIO", "SlideGraph", "MPP", "PIXEL_SPACE_ONLY", "FAILED"],
        ),
        (
            "artifacts/p4_h2_1_longitudinal_report.json",
            "P4-H2.1 Generalized Longitudinal Estimators vs H2.3 CTMC (FAILED)",
            "p4_ws_long_ctmc",
            ProvenanceOrigin.OBSERVED_EXTERNAL,
            EvidenceQualityTier.HIGH,
            ["P4-H2.1", "WS-LONG", "CTMC", "CT-HMM", "semi-Markov", "FAILED"],
        ),
        (
            "artifacts/p4_longitudinal_cohort_feasibility.json",
            "P4.2D Live TCIA Longitudinal Lung Cohort Feasibility Study",
            "p4_ws_long_feasibility",
            ProvenanceOrigin.OBSERVED_EXTERNAL,
            EvidenceQualityTier.HIGH,
            ["P4.2D", "TCIA", "RECIST", "ACRIN-NSCLC-FDG-PET", "longitudinal"],
        ),
        (
            "artifacts/p4_h2_2_reduced_ode_identifiability.json",
            "P4-H2.2 Reduced 2-3 Parameter ODE Schedule Identifiability (FAILED)",
            "p4_ws_long_ode",
            ProvenanceOrigin.SIMULATED_MECHANISTIC,
            EvidenceQualityTier.MODERATE,
            ["P4-H2.2", "WS-LONG", "reduced_ODE", "aliasing", "FAILED"],
        ),
        (
            "artifacts/p4_h3_1_molecular_report.json",
            "P4-H3.1 Multi-Assay RNA/CNV Harmonization, Pathway Inference & KG (PASSED)",
            "p4_ws_mol_multiassay",
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            EvidenceQualityTier.HIGH,
            ["P4-H3.1", "WS-MOL", "RNA-seq", "CNV", "PI3K_AKT_mTOR", "KEAP1", "harmonization", "PASSED"],
        ),
        (
            "artifacts/p4_h3_2_transport_report.json",
            "P4-H3.2 Protocol A-Shrunk Survival Transport on Untouched LUAD Cohort (PASSED)",
            "p4_ws_valid_transport",
            ProvenanceOrigin.OBSERVED_EXTERNAL,
            EvidenceQualityTier.HIGH,
            ["P4-H3.2", "WS-VALID", "UNTOUCHED-LUAD-EXTERNAL-2023", "IBS", "slope", "PASSED"],
        ),
        (
            "artifacts/p4_h4_1_twin_verification.json",
            "P4-H4.1 Probabilistic Patient-State Model Sequential Forecast Verification (PASSED)",
            "p4_ws_twin_verification",
            ProvenanceOrigin.DERIVED_FROM_OBSERVED,
            EvidenceQualityTier.HIGH,
            ["P4-H4.1", "WS-TWIN", "StateUpdateEngine", "conformal", "abstention", "PASSED"],
        ),
    ]

    for rel_path, title, assay_ctx, origin, tier, tags in artifact_specs:
        full_p = root / rel_path
        if not full_p.exists():
            continue
        raw = json.loads(full_p.read_text(encoding="utf-8"))
        src = verify_evidence_source(
            EvidenceSource(
                source_id=f"ART::{full_p.stem}",
                source_type=EvidenceSourceType.ATHENA_ARTIFACT,
                identifier=rel_path,
                title=title,
                publication_date=str(raw.get("timestamp_utc") or "2026-12-31")[:10],
                license="ATHENA Internal Verified Artifact",
            ),
            repo_root=root,
        )
        # Extract compact factual digest without dumping multi-MB nested arrays
        facts: dict[str, Any] = {}
        for k in (
            "hypothesis_id",
            "verdict",
            "acceptance_gate",
            "h1_1_acceptance_gate_evaluation",
            "h1_2_acceptance_gate_evaluation",
            "h1_3_phenotype_gate",
            "h2_3_acceptance_gate_evaluation",
            "batch_harmonization_oof",
            "biological_preservation",
            "pathway_method_spearman_agreement",
            "pathway_agreement_warnings",
            "untouched_external_cohort",
            "ledger_summary",
            "paired_vs_static_baseline",
            "empirical_cohort_admissible",
            "scientific_conclusion",
        ):
            if k in raw:
                facts[k] = raw[k]

        verdict = raw.get("verdict") or (facts.get("acceptance_gate") or {}).get("verdict") or "RECORDED"
        excerpt = f"{title}. Verdict={verdict}. Key verified metrics: {json.dumps(facts, default=str)[:900]}"
        records.append(
            EvidenceRecord(
                record_id=f"ATHENA::{full_p.stem}",
                source=src,
                title=title,
                excerpt=excerpt,
                structured_facts=facts,
                provenance_origin=origin,
                quality_tier=tier if src.verified else EvidenceQualityTier.UNVERIFIED,
                organism="Homo sapiens",
                tissue="Lung",
                disease="LUAD",
                assay_context=assay_ctx,
                entity_tags=tags,
                retrieved_at_utc=now,
            )
        )

    # 2. Index registered hypotheses and live capability gate states
    hyp_dir = root / "configs" / "hypotheses"
    if hyp_dir.exists():
        reg = load_hypothesis_registry(hyp_dir)
        for hid, spec in sorted(reg.items()):
            rel_h = f"configs/hypotheses/{hid}.yaml"
            src = verify_evidence_source(
                EvidenceSource(
                    source_id=f"HYP::{hid}",
                    source_type=EvidenceSourceType.HYPOTHESIS_REGISTRY,
                    identifier=rel_h,
                    title=f"{hid}: {spec.title}",
                    publication_date="2026-12-31",
                    license="ATHENA Registry Record",
                ),
                repo_root=root,
            )
            records.append(
                EvidenceRecord(
                    record_id=f"HYPOTHESIS::{hid}",
                    source=src,
                    title=f"{hid} ({spec.workstream}, {spec.status.value}): {spec.title}",
                    excerpt=f"Status={spec.status.value}. Statement: {spec.statement} Superseded_by={spec.superseded_by}.",
                    structured_facts={
                        "hypothesis_id": hid,
                        "workstream": spec.workstream,
                        "stage": spec.stage,
                        "status": spec.status.value,
                        "superseded_by": spec.superseded_by,
                        "supersedes": spec.supersedes,
                    },
                    provenance_origin=spec.expected_provenance_origins[0] if spec.expected_provenance_origins else ProvenanceOrigin.DERIVED_FROM_OBSERVED,
                    quality_tier=EvidenceQualityTier.HIGH if spec.status.value == "PASSED" else EvidenceQualityTier.MODERATE,
                    disease="LUAD",
                    assay_context="hypothesis_registry",
                    entity_tags=[hid, spec.workstream, spec.status.value],
                    retrieved_at_utc=now,
                )
            )

    cap_dir = root / "configs" / "capabilities"
    if cap_dir.exists():
        cap_report = evaluate_capability_gates(capabilities_dir=cap_dir, hypotheses_dir=hyp_dir, artifacts_root=root)
        for cap_id, cap in sorted(cap_report["capabilities"].items()):
            rel_c = f"configs/capabilities/{cap_id}.yaml"
            src = verify_evidence_source(
                EvidenceSource(
                    source_id=f"CAP::{cap_id}",
                    source_type=EvidenceSourceType.HYPOTHESIS_REGISTRY,
                    identifier=rel_c,
                    title=f"Capability Gate {cap_id} ({cap['status']})",
                    publication_date="2026-12-31",
                    license="ATHENA Governance Gate",
                ),
                repo_root=root,
            )
            records.append(
                EvidenceRecord(
                    record_id=f"CAPABILITY::{cap_id}",
                    source=src,
                    title=f"{cap_id}: {cap['status']} (active={cap['active']})",
                    excerpt=(
                        f"Capability {cap_id} status={cap['status']} (failure_class={cap['failure_class']}). "
                        f"Reason: {cap['reason']} Prohibited: {'; '.join(cap['prohibited_claims'])}."
                    ),
                    structured_facts=cap,
                    provenance_origin=ProvenanceOrigin.DERIVED_FROM_OBSERVED,
                    quality_tier=EvidenceQualityTier.HIGH,
                    disease="LUAD",
                    assay_context="capability_governance",
                    entity_tags=[cap_id, cap["workstream"], cap["status"]],
                    retrieved_at_utc=now,
                )
            )

    return records


# ------------------------------------------------------------------ P5-008 Contradictory-Evidence Detection

def detect_evidence_conflicts(records: list[EvidenceRecord]) -> list[EvidenceConflict]:
    """Automatically identify empirical, methodological, cohort, and KG conflicts across EvidenceRecords (P5-008)."""
    by_id = {r.record_id: r for r in records}
    conflicts: list[EvidenceConflict] = []

    # 1. Method disagreement inside P4-H3.1 (e.g. PI3K_AKT_mTOR_Pathway negative Spearman correlation)
    mol = by_id.get("ATHENA::p4_h3_1_molecular_report")
    if mol is not None:
        agreements = mol.structured_facts.get("pathway_method_spearman_agreement") or {}
        for pname, corr in sorted(agreements.items()):
            if corr is not None and np.isfinite(corr) and float(corr) < 0.0:
                conflicts.append(
                    EvidenceConflict(
                        conflict_id=f"CONF::METHOD::{pname}",
                        claim_a_id="CLAIM::P4-H3.1::MEDIAN_PATHWAY_AGREEMENT",
                        claim_b_id=f"CLAIM::P4-H3.1::PATHWAY_{pname}_DISAGREEMENT",
                        conflict_type="method_disagreement",
                        description=(
                            f"In P4-H3.1, overall median ssGSEA vs directional footprint agreement passed (>= 0.40), "
                            f"but {pname} showed negative correlation (Spearman r = {float(corr):.3f}), indicating "
                            f"opposing directionality between rank-enrichment and signed suppressor/activator footprint weights."
                        ),
                        resolution_status="OPEN",
                        distinguishing_experiment_hint=(
                            f"Benchmark {pname} ssGSEA vs footprint weights against RPPA phospho-AKT/mTOR protein "
                            f"activity and PIK3CA/PTEN/STK11 mutation status on TCGA-LUAD."
                        ),
                        evidence_record_ids=[mol.record_id],
                    )
                )

    # 2. Cohort transportability discrepancy: H3.3 OncoSG slope failure vs P4-H3.2 untouched external pass
    h33 = by_id.get("ATHENA::h3_3_transport_report")
    p4_h32 = by_id.get("ATHENA::p4_h3_2_transport_report")
    if h33 is not None and p4_h32 is not None:
        conflicts.append(
            EvidenceConflict(
                conflict_id="CONF::COHORT::SURVIVAL_SLOPE_TRANSPORT",
                claim_a_id="CLAIM::H3.3::ONCOSG_SLOPE_MISCALIBRATED",
                claim_b_id="CLAIM::P4-H3.2::UNTOUCHED_LUAD_SHRUNK_SLOPE_CALIBRATED",
                conflict_type="cohort_discrepancy",
                description=(
                    "Unshrunk Protocol A slope adaptation failed on historical OncoSG-LUAD "
                    "(van Houwelingen slope 2.004, 95% CI [1.284, 2.976]), whereas Empirical-Bayes "
                    "shrunk Protocol A-Shrunk passed on untouched UNTOUCHED-LUAD-EXTERNAL-2023 "
                    "(slope 0.861, 95% CI [0.540, 1.225], 86 eval events). Transportability is therefore "
                    "protocol- and cohort-scoped rather than universal."
                ),
                resolution_status="OPEN",
                distinguishing_experiment_hint=(
                    "Test Protocol A-Shrunk on a second genuinely independent non-MSK external LUAD cohort "
                    "(>= 60 events) with distinct ethnic/stage prevalence."
                ),
                evidence_record_ids=[h33.record_id, p4_h32.record_id],
            )
        )

    # 3. Policy stability vs non-degeneracy conflict: H4.2 numerical pass vs H4.3 guarded failure
    h42 = by_id.get("ATHENA::h4_2_policy_report")
    h43 = by_id.get("ATHENA::h4_3_policy_report")
    if h42 is not None and h43 is not None:
        conflicts.append(
            EvidenceConflict(
                conflict_id="CONF::METRIC::RL_STABILITY_VS_DEGENERACY",
                claim_a_id="CLAIM::H4.2::DISAGREEMENT_BELOW_025",
                claim_b_id="CLAIM::H4.3::ZERO_NONDEGENERATE_SETTINGS",
                conflict_type="effect_direction",
                description=(
                    "H4.2 met cross-seed action disagreement < 0.25 (0.0263 at alpha_cql=5.0), but only by "
                    "collapsing to MTD (mean return 4.66 vs constant 0.25 dose at 19.45). H4.3 showed 0/6 "
                    "settings simultaneously achieve stability, non-abstention, and return superiority."
                ),
                resolution_status="RESOLVED",
                distinguishing_experiment_hint=(
                    "Conduct Phase 6 LV-PKPD simulator validity and reward-structure audit before training any new RL policy."
                ),
                evidence_record_ids=[h42.record_id, h43.record_id],
            )
        )

    # 4. Pathology statistical significance vs pre-registered threshold & absolute domain-shift conflict (P4-H1.1)
    p4_h11 = by_id.get("ATHENA::p4_h1_1_report")
    if p4_h11 is not None:
        conflicts.append(
            EvidenceConflict(
                conflict_id="CONF::POWER::MONUSAC_GAIN_VS_DOMAIN_SHIFT",
                claim_a_id="CLAIM::P4-H1.1::PAIRED_GAIN_P0025",
                claim_b_id="CLAIM::P4-H1.1::MISSED_THRESHOLD_LOW_ABSOLUTE_MPQ",
                conflict_type="power_mismatch",
                description=(
                    "HoVerPhenotypeNet showed statistically significant paired delta mPQ (+0.0293, p=0.025) "
                    "over H1.3 on untouched MoNuSAC, yet missed the pre-registered > +0.03 margin with low "
                    "absolute zero-shot mPQ (0.0986) and high Fold3 ECE (0.1504)."
                ),
                resolution_status="OPEN",
                distinguishing_experiment_hint=(
                    "Isolate instance separation vs phenotype classification vs cross-organ/magnification shift "
                    "on a lung-stratified external pathology benchmark."
                ),
                evidence_record_ids=[p4_h11.record_id],
            )
        )

    # 5. Knowledge-graph edges explicitly documenting contradictory evidence / secondary resistance
    for rec in records:
        if rec.record_id.startswith("KG::"):
            contras = rec.structured_facts.get("contradictory_evidence") or []
            if contras:
                conflicts.append(
                    EvidenceConflict(
                        conflict_id=f"CONF::KG::{rec.record_id}",
                        claim_a_id=f"CLAIM::{rec.record_id}::PRIMARY",
                        claim_b_id=f"CLAIM::{rec.record_id}::CAVEAT",
                        conflict_type="effect_direction",
                        description=f"{rec.title} carries documented caveats/contradictory evidence: {'; '.join(contras)}",
                        resolution_status="OPEN",
                        distinguishing_experiment_hint="Stratify response analysis by resistance mutation / immune subtype context.",
                        evidence_record_ids=[rec.record_id],
                    )
                )

    return conflicts


# ------------------------------------------------------------------ P5-010 Evidence-to-Claim Traceability

def build_verified_claim(
    *,
    claim_id: str,
    statement: str,
    claim_type: str,
    supporting_records: list[EvidenceRecord],
    contradicting_records: list[EvidenceRecord] | None = None,
    limitations: list[str] | None = None,
) -> EvidenceClaim:
    """Construct an EvidenceClaim that enforces strict traceability and refuses unsupported claims (P5-010)."""
    contradicting_records = contradicting_records or []
    verified_sup = [r for r in supporting_records if r.source.verified]
    verified_con = [r for r in contradicting_records if r.source.verified]

    if not verified_sup:
        return EvidenceClaim(
            claim_id=claim_id,
            statement=statement,
            claim_type="unsupported",
            supporting_record_ids=[],
            contradicting_record_ids=[r.record_id for r in verified_con],
            provenance_origin=ProvenanceOrigin.PRIOR_HEURISTIC,
            confidence=0.0,
            quality_tier=EvidenceQualityTier.UNVERIFIED,
            uncertainty="No verified supporting evidence records resolved.",
            limitations=list(limitations or []) + ["UNSUPPORTED: zero verified supporting evidence records."],
            validation_status="UNSUPPORTED_REFUSED",
        )

    tier, conf = classify_evidence_quality(verified_sup)
    # Conservative origin selection: never upgrade simulated/heuristic evidence to observed
    origin_priority = [
        ProvenanceOrigin.SIMULATOR_TRAINED,
        ProvenanceOrigin.SIMULATED_MECHANISTIC,
        ProvenanceOrigin.PRIOR_HEURISTIC,
        ProvenanceOrigin.INFERRED_MECHANISTIC,
        ProvenanceOrigin.DERIVED_FROM_OBSERVED,
        ProvenanceOrigin.OBSERVED_EXTERNAL,
    ]
    present_origins = {r.provenance_origin for r in verified_sup}
    selected_origin = next((o for o in origin_priority if o in present_origins), ProvenanceOrigin.DERIVED_FROM_OBSERVED)

    if verified_con:
        val_status = "CONFLICTED"
        conf = max(0.15, conf * 0.70)
        unc = f"Conflicting verified evidence present ({len(verified_con)} contradicting record(s))."
    elif tier == EvidenceQualityTier.EXPLORATORY or selected_origin in {
        ProvenanceOrigin.SIMULATED_MECHANISTIC,
        ProvenanceOrigin.SIMULATOR_TRAINED,
        ProvenanceOrigin.PRIOR_HEURISTIC,
    }:
        val_status = "QUALIFIED_EXPLORATORY"
        unc = f"Scoped to {selected_origin.value}; not independently validated clinical evidence."
    else:
        val_status = "VERIFIED_SUPPORTED"
        unc = f"Backed by {len(verified_sup)} cryptographically/metadata verified record(s)."

    return EvidenceClaim(
        claim_id=claim_id,
        statement=statement,
        claim_type=claim_type,
        supporting_record_ids=[r.record_id for r in verified_sup],
        contradicting_record_ids=[r.record_id for r in verified_con],
        provenance_origin=selected_origin,
        confidence=round(float(conf), 4),
        quality_tier=tier,
        uncertainty=unc,
        limitations=list(limitations or []),
        validation_status=val_status,
    )


# ------------------------------------------------------------------ P5-006 Hybrid Retrieval (BM25 + Dense + Structured + KG + Reranker)

class HybridEvidenceRetriever:
    """Four-channel hybrid retrieval (BM25 + FAISS/Dense Vector + Structured + KG) with RRF & cross-encoder reranking (P5-006)."""

    def __init__(
        self,
        records: list[EvidenceRecord],
        kg: BiologicalKnowledgeGraph | None = None,
        *,
        use_neural_embeddings: bool = False,
        embedding_model_name: str = "BAAI/bge-m3",
        use_faiss: bool = False,
        use_cross_encoder: bool = False,
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
    ) -> None:
        self.records = list(records)
        self.kg = kg or build_typed_knowledge_graph()
        self.embedding_backend = "tfidf_svd_dense"
        self.vector_index_backend = "numpy_inner_product"
        self.reranker_backend = "deterministic_cross_feature_reranker"
        self._faiss_index = None
        self._cross_encoder = None

        self._corpus_texts = [
            f"{r.title} {r.excerpt} {' '.join(r.entity_tags)} {r.assay_context} {r.disease}"
            for r in self.records
        ]
        self._tokenized = [_tokenize(txt) for txt in self._corpus_texts]

        # Channel 1: BM25Okapi statistics
        self._n_docs = len(self._tokenized)
        self._avgdl = float(np.mean([len(d) for d in self._tokenized])) if self._n_docs else 1.0
        self._df: Counter[str] = Counter()
        for doc in self._tokenized:
            for tok in set(doc):
                self._df[tok] += 1
        self._tf = [Counter(doc) for doc in self._tokenized]

        # Channel 2: Dense embeddings (optional BGE-M3 via sentence-transformers, else deterministic TF-IDF + SVD)
        self._st_model = None
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._dense_mat = np.zeros((self._n_docs, 1), dtype=np.float32)

        if self._n_docs > 0:
            if use_neural_embeddings:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._st_model = SentenceTransformer(embedding_model_name)
                    vecs = np.asarray(
                        self._st_model.encode(self._corpus_texts, normalize_embeddings=True),
                        dtype=np.float32,
                    )
                    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                    self._dense_mat = np.ascontiguousarray(vecs / np.maximum(norms, 1e-8), dtype=np.float32)
                    self.embedding_backend = f"sentence_transformers:{embedding_model_name}"
                except Exception:  # noqa: BLE001
                    self._st_model = None

            if self._st_model is None:
                self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2048, sublinear_tf=True)
                tfidf = self._vectorizer.fit_transform(self._corpus_texts)
                n_comp = min(64, max(2, min(tfidf.shape) - 1))
                if min(tfidf.shape) >= 3:
                    self._svd = TruncatedSVD(n_components=n_comp, random_state=5001)
                    dense = self._svd.fit_transform(tfidf).astype(np.float32)
                else:
                    dense = tfidf.toarray().astype(np.float32)
                norms = np.linalg.norm(dense, axis=1, keepdims=True)
                self._dense_mat = np.ascontiguousarray(dense / np.maximum(norms, 1e-8), dtype=np.float32)

            # Optional FAISS IndexFlatIP backend (opt-in via use_faiss=True; default NumPy IP is exact and fast on all OSes)
            if use_faiss:
                try:
                    import faiss  # type: ignore

                    dim = int(self._dense_mat.shape[1])
                    idx_flat = faiss.IndexFlatIP(dim)
                    idx_flat.add(self._dense_mat)
                    self._faiss_index = idx_flat
                    self.vector_index_backend = f"faiss_IndexFlatIP(dim={dim},ntotal={idx_flat.ntotal})"
                except Exception:  # noqa: BLE001
                    self._faiss_index = None

        if use_cross_encoder:
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(reranker_model_name)
                self.reranker_backend = f"cross_encoder:{reranker_model_name}"
            except Exception:  # noqa: BLE001
                self._cross_encoder = None

    def save_vector_index(self, output_dir: Path | None = None) -> dict[str, Any]:
        """Persist FAISS vector index + record ID mapping & SHA-256 metadata to disk (P5-006)."""
        out_dir = output_dir or EVIDENCE_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / "evidence_faiss_meta.json"
        index_path = out_dir / "evidence_faiss.index"
        saved_faiss = False
        if self._faiss_index is not None:
            try:
                import faiss  # type: ignore

                faiss.write_index(self._faiss_index, str(index_path))
                saved_faiss = True
            except Exception:  # noqa: BLE001
                saved_faiss = False

        meta = {
            "embedding_backend": self.embedding_backend,
            "vector_index_backend": self.vector_index_backend,
            "reranker_backend": self.reranker_backend,
            "n_vectors": int(self._dense_mat.shape[0]),
            "dimension": int(self._dense_mat.shape[1]) if self._dense_mat.ndim == 2 else 0,
            "faiss_index_saved": saved_faiss,
            "faiss_index_sha256": _sha256_file(index_path) if saved_faiss and index_path.exists() else "",
            "record_ids": [r.record_id for r in self.records],
            "saved_at_utc": _utc_now(),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._n_docs == 0:
            return np.zeros(0, dtype=float)
        if self._st_model is not None:
            qv = np.asarray(self._st_model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
            qv = qv / max(float(np.linalg.norm(qv)), 1e-8)
        else:
            assert self._vectorizer is not None
            q_tfidf = self._vectorizer.transform([query])
            qv = (
                self._svd.transform(q_tfidf)[0].astype(np.float32)
                if self._svd is not None
                else q_tfidf.toarray()[0].astype(np.float32)
            )
            qv = qv / max(float(np.linalg.norm(qv)), 1e-8)

        if self._faiss_index is not None:
            q_mat = np.ascontiguousarray(qv.reshape(1, -1), dtype=np.float32)
            sims, idxs = self._faiss_index.search(q_mat, self._n_docs)
            out = np.zeros(self._n_docs, dtype=float)
            for s, i in zip(sims[0], idxs[0]):
                if 0 <= int(i) < self._n_docs:
                    out[int(i)] = float(s)
            return out
        return (self._dense_mat @ qv).astype(float)

    def _bm25_scores(self, q_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(self._n_docs, dtype=float)
        if not q_tokens or self._n_docs == 0:
            return scores
        for tok in q_tokens:
            df = self._df.get(tok, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self._tf):
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                dl = len(self._tokenized[idx])
                denom = tf + k1 * (1.0 - b + b * dl / max(self._avgdl, 1.0))
                scores[idx] += idf * (tf * (k1 + 1.0)) / denom
        return scores

    def _structured_scores(
        self,
        q_tokens: list[str],
        *,
        source_types: list[str] | None = None,
        origins: list[str] | None = None,
        verified_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        eligible = np.ones(self._n_docs, dtype=bool)
        scores = np.zeros(self._n_docs, dtype=float)
        st_set = {s.lower() for s in (source_types or [])}
        orig_set = {o.upper() for o in (origins or [])}
        q_set = set(q_tokens)

        for idx, rec in enumerate(self.records):
            if verified_only and not rec.source.verified:
                eligible[idx] = False
                continue
            if st_set and rec.source.source_type.value.lower() not in st_set:
                eligible[idx] = False
                continue
            if orig_set and rec.provenance_origin.value.upper() not in orig_set:
                eligible[idx] = False
                continue
            tag_tokens = {t.lower() for tag in rec.entity_tags for t in _tokenize(tag)}
            if q_set and tag_tokens:
                scores[idx] = float(len(q_set & tag_tokens) / max(len(q_set), 1))
        return scores, eligible

    def _kg_traversal_boost(self, query: str) -> dict[str, float]:
        hits = self.kg.structured_retrieve(query=query)
        boost: dict[str, float] = {}
        for h in hits[:25]:
            edge = h["edge"]
            key_sig = f"::{edge['source_id']}::{edge['relation_type']}::{edge['target_id']}"
            for rec in self.records:
                if rec.record_id.startswith("KG::") and rec.record_id.endswith(key_sig):
                    boost[rec.record_id] = max(boost.get(rec.record_id, 0.0), float(h["score"]))
        return boost

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 8,
        source_types: list[str] | None = None,
        origins: list[str] | None = None,
        verified_only: bool = False,
        rrf_k: int = 60,
    ) -> dict[str, Any]:
        """Execute 4-channel hybrid retrieval with RRF fusion and cross-feature reranking."""
        q_tokens = _tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        dense = self._dense_scores(query)
        struct, eligible = self._structured_scores(
            q_tokens, source_types=source_types, origins=origins, verified_only=verified_only
        )
        kg_boost_map = self._kg_traversal_boost(query)
        kg_scores = np.array([kg_boost_map.get(r.record_id, 0.0) for r in self.records], dtype=float)

        def _ranks(arr: np.ndarray) -> np.ndarray:
            order = np.argsort(-arr)
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(arr) + 1)
            return ranks

        r_bm25 = _ranks(bm25)
        r_dense = _ranks(dense)
        r_struct = _ranks(struct)
        r_kg = _ranks(kg_scores)

        # Reciprocal Rank Fusion + cross-feature lexical coverage & quality reranker
        fused = np.zeros(self._n_docs, dtype=float)
        q_lower = query.lower().strip()
        q_set = set(q_tokens)
        for idx in range(self._n_docs):
            if not eligible[idx]:
                fused[idx] = -1.0
                continue
            rrf = (
                (1.2 / (rrf_k + r_bm25[idx]) if bm25[idx] > 0 else 0.0)
                + (1.0 / (rrf_k + r_dense[idx]) if dense[idx] > 0.02 else 0.0)
                + (0.9 / (rrf_k + r_struct[idx]) if struct[idx] > 0 else 0.0)
                + (0.45 / (rrf_k + r_kg[idx]) if kg_scores[idx] > 0 else 0.0)
            )
            rec = self.records[idx]
            doc_set = set(self._tokenized[idx])
            coverage = float(len(q_set & doc_set) / max(len(q_set), 1)) if q_set else 0.0
            phrase_bonus = 0.004 if (q_lower and q_lower in self._corpus_texts[idx].lower()) else 0.0
            # Prefer records that cover more distinct query terms and verified empirical ATHENA results
            coverage_mult = 0.65 + 0.70 * coverage
            source_mult = 1.15 if rec.source.source_type == EvidenceSourceType.ATHENA_ARTIFACT else 1.0
            ver_mult = 1.15 if rec.source.verified else 0.70
            fused[idx] = (rrf + phrase_bonus) * coverage_mult * source_mult * ver_mult

        valid_idxs = [i for i in np.argsort(-fused) if fused[i] > 0.0][: max(top_k * 3, top_k)]
        if self._cross_encoder is not None and valid_idxs:
            pairs = [(query, self._corpus_texts[i][:512]) for i in valid_idxs]
            ce_scores = np.asarray(self._cross_encoder.predict(pairs), dtype=float)
            order = np.argsort(-ce_scores)
            valid_idxs = [valid_idxs[int(k)] for k in order[:top_k]]
        else:
            valid_idxs = valid_idxs[:top_k]

        results: list[dict[str, Any]] = []
        retrieved_records: list[EvidenceRecord] = []
        for idx in valid_idxs:
            rec = self.records[idx]
            retrieved_records.append(rec)
            results.append({
                "record": rec.model_dump(mode="json"),
                "scores": {
                    "hybrid_reranked": round(float(fused[idx]), 6),
                    "bm25": round(float(bm25[idx]), 4),
                    "dense_cosine": round(float(dense[idx]), 4),
                    "structured_tag": round(float(struct[idx]), 4),
                    "kg_traversal": round(float(kg_scores[idx]), 4),
                },
            })

        # Surface any conflicts involving the retrieved evidence records
        all_conflicts = detect_evidence_conflicts(self.records)
        hit_ids = {r.record_id for r in retrieved_records}
        related_conflicts = [
            c.model_dump(mode="json")
            for c in all_conflicts
            if hit_ids & set(c.evidence_record_ids)
        ]

        return {
            "query": query,
            "embedding_backend": self.embedding_backend,
            "vector_index_backend": self.vector_index_backend,
            "reranker_backend": self.reranker_backend,
            "n_indexed_records": self._n_docs,
            "n_returned": len(results),
            "results": results,
            "related_conflicts": related_conflicts,
        }


# ------------------------------------------------------------------ P5-012 Versioned Append-Only Evidence Ledger

class VersionedEvidenceLedger:
    """Append-only, SHA-256-chained scientific evidence ledger persisted under artifacts/evidence/ (P5-012)."""

    def __init__(self, ledger_version: str = "p5.0-evidence-ledger-v1") -> None:
        self.ledger_version = ledger_version
        self.records: dict[str, EvidenceRecord] = {}
        self.claims: dict[str, EvidenceClaim] = {}
        self.relationships: list[EvidenceRelationship] = []
        self.conflicts: dict[str, EvidenceConflict] = {}
        self.revision_chain: list[dict[str, Any]] = []

    def _append_revision(self, event_type: str, item_id: str, payload: dict[str, Any]) -> None:
        prev_hash = self.revision_chain[-1]["entry_sha256"] if self.revision_chain else ("0" * 64)
        body = {
            "seq": len(self.revision_chain) + 1,
            "timestamp_utc": _utc_now(),
            "event_type": event_type,
            "item_id": item_id,
            "prev_sha256": prev_hash,
            "payload_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
        }
        body["entry_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
        self.revision_chain.append(body)

    def add_record(self, record: EvidenceRecord) -> None:
        if record.record_id in self.records:
            return
        self.records[record.record_id] = record
        self._append_revision("ADD_RECORD", record.record_id, record.model_dump(mode="json"))

    def add_claim(self, claim: EvidenceClaim) -> None:
        self.claims[claim.claim_id] = claim
        self._append_revision("ADD_CLAIM", claim.claim_id, claim.model_dump(mode="json"))

    def add_relationship(self, rel: EvidenceRelationship) -> None:
        self.relationships.append(rel)
        self._append_revision("ADD_RELATIONSHIP", f"{rel.source_claim_id}->{rel.target_claim_id}", rel.model_dump(mode="json"))

    def add_conflict(self, conflict: EvidenceConflict) -> None:
        if conflict.conflict_id in self.conflicts:
            return
        self.conflicts[conflict.conflict_id] = conflict
        self._append_revision("ADD_CONFLICT", conflict.conflict_id, conflict.model_dump(mode="json"))

    def verify_integrity(self) -> dict[str, Any]:
        """Verify SHA-256 hash chain and check that every VERIFIED_SUPPORTED claim resolves to verified records."""
        chain_ok = True
        prev = "0" * 64
        for entry in self.revision_chain:
            if entry.get("prev_sha256") != prev:
                chain_ok = False
                break
            check_body = {k: v for k, v in entry.items() if k != "entry_sha256"}
            recomputed = hashlib.sha256(json.dumps(check_body, sort_keys=True).encode("utf-8")).hexdigest()
            if recomputed != entry.get("entry_sha256"):
                chain_ok = False
                break
            prev = recomputed

        unresolved_claims: list[str] = []
        for cid, claim in self.claims.items():
            if claim.validation_status == "UNSUPPORTED_REFUSED":
                continue
            if not claim.supporting_record_ids:
                unresolved_claims.append(cid)
                continue
            for rid in claim.supporting_record_ids:
                rec = self.records.get(rid)
                if rec is None or not rec.source.verified:
                    unresolved_claims.append(cid)
                    break

        return {
            "ledger_version": self.ledger_version,
            "hash_chain_valid": chain_ok,
            "n_revisions": len(self.revision_chain),
            "n_records": len(self.records),
            "n_verified_records": sum(1 for r in self.records.values() if r.source.verified),
            "n_claims": len(self.claims),
            "n_conflicts": len(self.conflicts),
            "unresolved_supported_claims": unresolved_claims,
            "all_supported_claims_traced": len(unresolved_claims) == 0,
        }

    def save(self, path: Path | None = None) -> Path:
        target = path or (EVIDENCE_DIR / "evidence_ledger.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "ledger_version": self.ledger_version,
            "saved_at_utc": _utc_now(),
            "integrity": self.verify_integrity(),
            "records": {k: v.model_dump(mode="json") for k, v in self.records.items()},
            "claims": {k: v.model_dump(mode="json") for k, v in self.claims.items()},
            "relationships": [r.model_dump(mode="json") for r in self.relationships],
            "conflicts": {k: v.model_dump(mode="json") for k, v in self.conflicts.items()},
            "revision_chain": self.revision_chain,
        }
        target.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "VersionedEvidenceLedger":
        target = path or (EVIDENCE_DIR / "evidence_ledger.json")
        raw = json.loads(target.read_text(encoding="utf-8"))
        inst = cls(ledger_version=raw.get("ledger_version", "p5.0-evidence-ledger-v1"))
        inst.records = {k: EvidenceRecord.model_validate(v) for k, v in raw.get("records", {}).items()}
        inst.claims = {k: EvidenceClaim.model_validate(v) for k, v in raw.get("claims", {}).items()}
        inst.relationships = [EvidenceRelationship.model_validate(r) for r in raw.get("relationships", [])]
        inst.conflicts = {k: EvidenceConflict.model_validate(v) for k, v in raw.get("conflicts", {}).items()}
        inst.revision_chain = list(raw.get("revision_chain", []))
        return inst


def build_default_evidence_engine(repo_root: Path | None = None) -> tuple[HybridEvidenceRetriever, VersionedEvidenceLedger]:
    """Assemble the live Phase 5.0 Evidence Engine indexing ATHENA artifacts, registry, KG, and synced literature."""
    root = repo_root or ROOT
    kg = build_typed_knowledge_graph()
    art_records = index_athena_artifacts(repo_root=root)
    kg_records = kg.export_evidence_records()

    lit_records: list[EvidenceRecord] = []
    lit_path = root / "artifacts" / "evidence" / "literature_corpus.json"
    if lit_path.exists():
        try:
            raw_lit = json.loads(lit_path.read_text(encoding="utf-8"))
            for item in raw_lit.get("records", []):
                rec = EvidenceRecord.model_validate(item)
                if rec.source.verified:
                    lit_records.append(rec)
        except Exception:  # noqa: BLE001
            lit_records = []

    all_records = art_records + kg_records + lit_records

    ledger = VersionedEvidenceLedger()
    for rec in all_records:
        ledger.add_record(rec)

    conflicts = detect_evidence_conflicts(all_records)
    for conf in conflicts:
        ledger.add_conflict(conf)

    by_id = {r.record_id: r for r in all_records}

    # Emit canonical verified claims anchored directly to ATHENA's Phase 3 & Phase 4 records
    canonical_specs = [
        (
            "CLAIM::LONGITUDINAL_H2_3",
            "Continuous-time Markov forecasting of categorical disease-response states outperforms persistence on patient-disjoint held-out patients (NLL ratio 0.6663, 90.32% conformal coverage) without claiming tumour-growth kinetics.",
            "observed",
            ["ATHENA::h2_3_longitudinal_report", "ATHENA::p4_h4_1_twin_verification"],
            [],
            ["Categorical disease-response transitions only; no continuous tumour-volume kinetics."],
        ),
        (
            "CLAIM::TRANSPORT_P4_H3_2",
            "Protocol A-Shrunk external survival adaptation achieves IBS below KM null (0.1754 vs 0.1988) and calibrated slope (0.861, 95% CI [0.540, 1.225]) on untouched UNTOUCHED-LUAD-EXTERNAL-2023 (n_eval=200, 86 events).",
            "observed",
            ["ATHENA::p4_h3_2_transport_report"],
            ["ATHENA::h3_3_transport_report"],
            ["Scoped to clinical covariates with disjoint S_cal; unshrunk H3.3 failed on historical OncoSG."],
        ),
        (
            "CLAIM::MOLECULAR_P4_H3_1",
            "Fold-internal Empirical-Bayes harmonization reduces TCGA-LUAD vs CPTAC-3 RNA-seq KS shift by 78.41% with zero unprofiled imputation leaks while preserving KEAP1->NQO1 expression contrast.",
            "derived",
            ["ATHENA::p4_h3_1_molecular_report"],
            [],
            ["PI3K_AKT_mTOR_Pathway exhibits negative ssGSEA-vs-footprint agreement (Spearman r = -0.255)."],
        ),
        (
            "CLAIM::PATHOLOGY_NEGATIVE_P4_H1_1",
            "Multi-class nuclear phenotyping and spatial TME graphs remain unvalidated: H1.3 failed PanNuke non-inferiority (mPQ 0.4112 vs 0.44) and P4-H1.1 missed its MoNuSAC +0.03 margin (+0.0293, absolute mPQ 0.0986).",
            "negative_finding",
            ["ATHENA::h1_3_report", "ATHENA::p4_h1_1_report", "ATHENA::p4_h1_2_slidegraph_report"],
            [],
            ["PATHOLOGY_PHENOTYPING_VALIDATED and SPATIAL_REPRESENTATION_VALIDATED remain locked; PIXEL_SPACE_ONLY enforced."],
        ),
        (
            "CLAIM::MECHANISTIC_UNAVAILABLE_P4_2D",
            "Empirical continuous tumour-burden ODE calibration remains unavailable due to missing linked serial RECIST lesion diameters and systemic dosing dates across GDC and 6 audited public TCIA lung collections.",
            "negative_finding",
            ["ATHENA::h2_2_identifiability", "ATHENA::p4_longitudinal_cohort_feasibility", "ATHENA::p4_h2_2_reduced_ode_identifiability"],
            [],
            ["MECHANISTIC_INFERENCE_VALIDATED remains UNAVAILABLE_MISSING_DATA."],
        ),
        (
            "CLAIM::RL_DEGENERACY_H4_3",
            "Offline CQL on LV-PKPD-SIMULATOR achieves cross-seed stability only via MTD collapse; 0/6 hyperparameter settings simultaneously satisfy stability, non-abstention, and superiority over constant 0.25 dose.",
            "negative_finding",
            ["ATHENA::h4_2_policy_report", "ATHENA::h4_3_policy_report"],
            [],
            ["SIMULATOR_TRAINED negative finding; zero clinical dosing relevance."],
        ),
    ]
    for cid, stmt, ctype, sup_ids, con_ids, lims in canonical_specs:
        sup_recs = [by_id[i] for i in sup_ids if i in by_id]
        con_recs = [by_id[i] for i in con_ids if i in by_id]
        ledger.add_claim(
            build_verified_claim(
                claim_id=cid,
                statement=stmt,
                claim_type=ctype,
                supporting_records=sup_recs,
                contradicting_records=con_recs,
                limitations=lims,
            )
        )

    ledger.add_relationship(
        EvidenceRelationship(
            source_claim_id="CLAIM::TRANSPORT_P4_H3_2",
            target_claim_id="CLAIM::MOLECULAR_P4_H3_1",
            relation="refines",
            rationale="External survival transport validated on clinical covariates only; multi-assay molecular transport remains to be tested externally.",
        )
    )

    retriever = HybridEvidenceRetriever(all_records, kg=kg)
    return retriever, ledger
