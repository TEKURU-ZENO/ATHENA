"""ATHENA Phase 5.1 Retrieval Quality & Normalized FAISS-vs-NumPy Parity Benchmark (Finding F)."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages"))

from athena_intelligence.evidence_engine import (
    EVIDENCE_DIR,
    HybridEvidenceRetriever,
    build_default_evidence_engine,
)

GOLD_BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {
        "query": "PI3K_AKT_mTOR pathway harmonization KEAP1",
        "expected_record_prefixes": ["ATHENA::p4_h3_1_molecular_report", "KG::"],
        "expects_conflict": True,
    },
    {
        "query": "Protocol A-Shrunk external survival transport untouched LUAD IBS",
        "expected_record_prefixes": ["ATHENA::p4_h3_2_transport_report", "HYP::P4-H3.2"],
        "expects_conflict": False,
    },
    {
        "query": "MoNuSAC HoVerPhenotypeNet nuclei segmentation phenotyping mPQ",
        "expected_record_prefixes": ["ATHENA::p4_h1_1_report", "LIT::"],
        "expects_conflict": True,
    },
    {
        "query": "CQL offline RL policy MTD collapse return margin abstention",
        "expected_record_prefixes": ["ATHENA::h4_3_policy_report", "ATHENA::h4_2_policy_report"],
        "expects_conflict": True,
    },
    {
        "query": "H2.3 continuous-time Markov categorical longitudinal response conformal coverage",
        "expected_record_prefixes": ["ATHENA::h2_3_longitudinal_report", "ATHENA::p4_h4_1_twin_verification"],
        "expects_conflict": False,
    },
    {
        "query": "reduced ODE identifiability TCIA NBIA RECIST dosing unavailable",
        "expected_record_prefixes": ["ATHENA::p4_h2_2_reduced_ode_identifiability", "ATHENA::p4_longitudinal_cohort_feasibility"],
        "expects_conflict": False,
    },
    {
        "query": "PROGENy perturbation-response pathway activity Schubert",
        "expected_record_prefixes": ["LIT::", "ATHENA::p4_h3_1_molecular_report"],
        "expects_conflict": False,
    },
    {
        "query": "PanNuke fold3 nuclei segmentation Dead class H1.3",
        "expected_record_prefixes": ["ATHENA::h1_3_report", "LIT::"],
        "expects_conflict": False,
    },
]

PARAPHRASE_PAIRS: list[tuple[str, str]] = [
    (
        "PI3K_AKT_mTOR pathway harmonization KEAP1",
        "KEAP1 and PI3K_AKT_mTOR transcriptional pathway concordance after harmonization",
    ),
    (
        "Protocol A-Shrunk external survival transport IBS",
        "External LUAD survival hazard adaptation IBS below KM null",
    ),
    (
        "CQL offline RL policy MTD collapse",
        "Offline reinforcement learning conservative Q-learning degeneracy to maximum tolerated dose",
    ),
    (
        "MoNuSAC HoVerPhenotypeNet nuclei segmentation",
        "Multi-organ nuclei segmentation and phenotype classification on MoNuSAC benchmark",
    ),
]


def run_retrieval_benchmark(*, test_faiss_parity: bool = False) -> dict[str, Any]:
    retriever, ledger = build_default_evidence_engine()

    # Check exact L2 unit-norm normalization of indexed vectors
    norms = np.linalg.norm(retriever._dense_mat, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0))) if len(norms) else 0.0

    recalls_at_5: list[float] = []
    precisions_at_3: list[float] = []
    mrrs: list[float] = []
    latencies_ms: list[float] = []
    source_types_seen: set[str] = set()
    conflict_hits = 0
    conflict_total = 0
    verified_returned = 0
    total_returned = 0

    for case in GOLD_BENCHMARK_QUERIES:
        t0 = time.perf_counter()
        out = retriever.retrieve(case["query"], top_k=5, verified_only=True)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        hits = out["results"]
        hit_ids = [h["record"]["record_id"] for h in hits]
        for h in hits:
            source_types_seen.add(h["record"]["source"]["source_type"])
            total_returned += 1
            if h["record"]["source"]["verified"]:
                verified_returned += 1

        prefixes = case["expected_record_prefixes"]
        matched_prefixes = sum(1 for pref in prefixes if any(rid.startswith(pref) for rid in hit_ids))
        recalls_at_5.append(matched_prefixes / max(len(prefixes), 1))

        top3_rel = sum(1 for rid in hit_ids[:3] if any(rid.startswith(pref) for pref in prefixes))
        precisions_at_3.append(top3_rel / max(min(3, len(hit_ids)), 1))

        rr = 0.0
        for rank_idx, rid in enumerate(hit_ids, start=1):
            if any(rid.startswith(pref) for pref in prefixes):
                rr = 1.0 / rank_idx
                break
        mrrs.append(rr)

        if case["expects_conflict"]:
            conflict_total += 1
            if out.get("related_conflicts"):
                conflict_hits += 1

    # Query paraphrase robustness (top-5 Jaccard overlap)
    paraphrase_jaccards: list[float] = []
    for q1, q2 in PARAPHRASE_PAIRS:
        s1 = {h["record"]["record_id"] for h in retriever.retrieve(q1, top_k=5, verified_only=True)["results"]}
        s2 = {h["record"]["record_id"] for h in retriever.retrieve(q2, top_k=5, verified_only=True)["results"]}
        paraphrase_jaccards.append(len(s1 & s2) / max(len(s1 | s2), 1))

    # Optional normalized FAISS IndexFlatIP vs NumPy cosine parity check
    faiss_parity: dict[str, Any] = {"tested": False, "exact_top5_parity_rate": None, "max_score_abs_diff": None}
    if test_faiss_parity:
        r_faiss = HybridEvidenceRetriever(retriever.records, kg=retriever.kg, use_faiss=True)
        if r_faiss._faiss_index is not None:
            exact_matches = 0
            max_diff = 0.0
            for case in GOLD_BENCHMARK_QUERIES:
                d_np = retriever._dense_scores(case["query"])
                d_fa = r_faiss._dense_scores(case["query"])
                max_diff = max(max_diff, float(np.max(np.abs(d_np - d_fa))))
                top_np = list(np.argsort(-d_np)[:5])
                top_fa = list(np.argsort(-d_fa)[:5])
                if top_np == top_fa:
                    exact_matches += 1
            faiss_parity = {
                "tested": True,
                "faiss_backend": r_faiss.vector_index_backend,
                "exact_top5_parity_rate": round(exact_matches / len(GOLD_BENCHMARK_QUERIES), 4),
                "max_score_abs_diff": round(max_diff, 8),
            }

    return {
        "benchmark_id": "P5.1-RETRIEVAL-QUALITY-BENCHMARK",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_indexed_records": len(retriever.records),
        "n_gold_queries": len(GOLD_BENCHMARK_QUERIES),
        "embedding_backend": retriever.embedding_backend,
        "vector_index_backend": retriever.vector_index_backend,
        "reranker_backend": retriever.reranker_backend,
        "indexed_vectors_unit_normalized": bool(max_norm_err < 1e-4),
        "max_unit_norm_error": round(max_norm_err, 8),
        "metrics": {
            "mean_recall_at_5": round(float(np.mean(recalls_at_5)), 4),
            "mean_precision_at_3": round(float(np.mean(precisions_at_3)), 4),
            "mean_reciprocal_rank": round(float(np.mean(mrrs)), 4),
            "citation_verification_precision": round(verified_returned / max(total_returned, 1), 4),
            "contradictory_evidence_retrieval_rate": round(conflict_hits / max(conflict_total, 1), 4),
            "paraphrase_top5_jaccard_mean": round(float(np.mean(paraphrase_jaccards)), 4),
            "source_types_retrieved": sorted(source_types_seen),
            "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
            "dense_matrix_bytes": int(retriever._dense_mat.nbytes),
        },
        "faiss_vs_numpy_parity": faiss_parity,
    }


def main() -> None:
    report = run_retrieval_benchmark(test_faiss_parity=False)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVIDENCE_DIR / "p5_retrieval_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
