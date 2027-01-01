# ATHENA Phase 5 — Master Technical Blueprint
## Evidence-Grounded Scientific Intelligence & Discovery Engine

- **Document Status**: Pre-Implementation Engineering Specification (`v5.0-draft1` — ready for Phase 5.0 review)
- **Baseline Release**: `v4.0-phase4-closeout` (`930b7a3c5747b1a91d40562de116059103962eaf`) + Phase 4.1 Hardening Patch (Twin API capability gate, timeline replay, biological-preservation audit, enriched KG evidence semantics, green hosted CI)
- **Historical Lineage**: `v2.4-research-freeze` (`b314520`) $\to$ `v3.0-phase3-closeout` (`fa68b5b`) $\to$ `v4.0-phase4-closeout` (`930b7a3`) $\to$ Phase 5
- **Mission**: *Enable ATHENA to take a scientific question, retrieve and verify internal and external evidence, distinguish what is known from what is unknown or contradictory, formulate falsifiable hypotheses with competing explanations, design and execute registered analyses under human oversight, falsify its own proposals, and accumulate verifiable scientific memory.*

> [!IMPORTANT]
> **Three Authority Boundaries Locked Throughout Phase 5**
> 1. **Restricted Research Assistant (`RESEARCH_ASSISTANT_RESTRICTED`)**: Scoped, capability-gated, evidence-linked, and human-supervised. This is the target deliverable of Phase 5.
> 2. **Global Scientific Autonomy (`SCIENTIFIC_AUTONOMY_ENABLED` / Phase 3 `WS5`)**: Remains **hard-locked** (`HTTP 423` on `/api/v1/intelligence/synthesize`, `WorkstreamGateLockedError`) throughout Phase 5. Phase 5 must never weaken or bypass global WS5.
> 3. **Clinical Decision-Making**: Permanently outside system authority. No agent, assistant mode, or workflow may issue clinical dosing or patient-management recommendations.
> 4. **Six Immutable Provenance Origins**: `OBSERVED_EXTERNAL`, `DERIVED_FROM_OBSERVED`, `PRIOR_HEURISTIC`, `INFERRED_MECHANISTIC`, `SIMULATED_MECHANISTIC`, and `SIMULATOR_TRAINED` remain unchanged across every new contract.

---

## 1. System Architecture & Multi-Agent Orchestration Topology

Phase 5 is **not** an LLM wrapper around ATHENA's API. All scientific execution remains deterministic inside Python packages (`athena_omics`, `athena_longitudinal`, `athena_transport`, `athena_vision`, `athena_simulation`, `athena_twin`, `athena_registry`). Specialist agents operate exclusively over typed contracts and emit `AgentProposal` objects; only the deterministic orchestrator and `athena_registry` governance layer can register, execute, or record scientific outputs.

### Phase 5 Execution Flow & Dependency Architecture

```mermaid
flowchart TD
    Q["Researcher Question / Model Residual / Failed Experiment"]
    P50["P5.0: Evidence & Knowledge Engine<br/>Hybrid Retrieval (BM25 + BGE-M3 + Reranker + KG + ATHENA Artifacts)"]
    P51["P5.1: Hypothesis Generation & Criticism<br/>Competing Mechanisms + Confounders + Falsification Criteria"]
    P52["P5.2: Experiment Design & Registration<br/>Feasibility + Consumed-Split Lock + Power + Frozen Hash"]
    APPR{{"Human Approval Checkpoint<br/>(New Dataset / Compute / Sensitive Op)"}}
    P53["P5.3: Multi-Agent Orchestrator (athena_orchestration / LangGraph)<br/>12 Bounded Specialist Agents -> Typed AgentProposal Only"]
    P54["P5.4: Sandboxed Execution & Falsification Engine<br/>Deterministic Python Packages -> PASSED / FAILED / INCONCLUSIVE"]
    P55["P5.5: Cumulative Scientific Memory<br/>Lineage + Negative-Result Retention + Consumed Splits"]
    P56["P5.6: Restricted Research Assistant API & UI<br/>Advisory / Supervised / Evidence-Linked Answers"]
    WS5["Global WS5 Autonomy Route (/api/v1/intelligence/synthesize)<br/>PERMANENT HTTP 423 LOCKOUT"]

    Q --> P50 --> P51 --> P52 --> APPR
    APPR -->|"Approved"| P54
    P53 -. "Typed Proposals Only" .-> P50
    P53 -. "Typed Proposals Only" .-> P51
    P53 -. "Typed Proposals Only" .-> P52
    P53 -. "Typed Critique" .-> P54
    P54 --> P55 --> P50
    P55 --> P56
    P56 -.-x|"Blocked"| WS5
```

### Repository & Package Layout Evolution

```text
packages/
├── athena_contracts/        # Add P5 typed evidence, hypothesis, protocol, agent, falsification & memory schemas
├── athena_registry/         # Enforce ExperimentSpecification registration, consumed-split locks & RESEARCH_ASSISTANT_RESTRICTED gate
├── athena_knowledge/        # Enriched evidence-semantics KG (source_id_ref, evidence_type, directionality, epistemic status, conflicts)
├── athena_intelligence/     # P5.0 Evidence Engine, P5.1 Hypothesis & Criticism, P5.2 Experiment Planner, P5.4 Falsification, P5.5 Memory
├── athena_orchestration/    # NEW (P5.3): Bounded multi-agent LangGraph orchestrator
│   ├── __init__.py
│   ├── state.py             # ResearchSessionState
│   ├── graph.py             # Deterministic LangGraph DAG with approval interrupts & replay
│   ├── router.py            # Specialist agent routing & disagreement resolution
│   ├── permissions.py       # Capability-gate & read-only / proposal-only RBAC checks
│   ├── agents/              # 12 bounded specialist agents (typed input -> AgentProposal)
│   ├── workflows/           # End-to-end research loop & replay workflows
│   └── receipts/            # Auditable AgentExecutionReceipt persistence
└── [existing scientific packages unchanged as deterministic execution backends]

configs/
├── hypotheses/              # Immutable Phase 3 & Phase 4 records + newly registered Phase 5 specs
├── capabilities/            # 9 capability gates (RESEARCH_ASSISTANT_RESTRICTED gated by P5 exit suite)
├── agents/                  # Declarative agent permission manifests, tool allowlists, budgets & timeouts
└── experiments/             # Frozen ExperimentSpecification YAML templates

artifacts/
├── evidence/                # Versioned evidence ledger snapshots & retrieval audit logs
├── hypotheses/              # Generated hypotheses, alternatives & duplicate-detection logs
├── experiments/             # Frozen experiment protocols & execution receipts
├── falsification/           # FalsificationReport bundles & negative-result records
├── scientific_memory/       # Cumulative ScientificMemoryRecord lineage store
└── reproducibility/         # Full-data verification receipts & replay bundles
```

---

## 2. Typed Data Contracts (`packages/athena_contracts/`)

All contracts extend `pydantic.BaseModel`, enforce strict validation, and preserve `ProvenanceOrigin`:

| Contract | Module | Mandatory Core Fields | Governance Invariant |
| :--- | :--- | :--- | :--- |
| `EvidenceSource` | `athena_contracts` | `source_id`, `source_type` (`literature` \| `athena_artifact` \| `curated_db` \| `cohort_manifest`), `identifier` (DOI/PMID/artifact path), `sha256_or_version`, `publication_date`, `license`, `verified: bool` | Unverified sources cannot elevate claim confidence |
| `EvidenceRecord` | `athena_contracts` | `record_id`, `source: EvidenceSource`, `excerpt`, `structured_facts`, `provenance_origin`, `quality_tier` (`high` \| `moderate` \| `exploratory` \| `unverified`), `organism`, `disease`, `assay_context`, `retrieved_at_utc` | Distinguishes ATHENA-reproduced results from literature statements |
| `EvidenceClaim` | `athena_contracts` | `claim_id`, `statement`, `claim_type` (`observed` \| `derived` \| `mechanistic_hypothesis` \| `negative_finding`), `supporting_record_ids`, `contradicting_record_ids`, `provenance_origin`, `confidence`, `uncertainty`, `limitations` | Zero supporting records $\implies$ refused or tagged `UNSUPPORTED` |
| `EvidenceRelationship` | `athena_contracts` | `source_claim_id`, `target_claim_id`, `relation` (`supports` \| `contradicts` \| `refines` \| `supersedes`), `rationale` | Enables structured contradiction graphs |
| `EvidenceConflict` | `athena_contracts` | `conflict_id`, `claim_a_id`, `claim_b_id`, `conflict_type` (`effect_direction` \| `cohort_discrepancy` \| `method_disagreement` \| `power_mismatch`), `resolution_status`, `distinguishing_experiment_hint` | Forces conflicting results (e.g., `PI3K_AKT_mTOR` `-0.255`) into explicit open questions |
| `ResearchQuestion` | `athena_contracts` | `question_id`, `prompt`, `biological_scope`, `trigger_source` (`researcher` \| `model_residual` \| `failed_experiment` \| `evidence_conflict`), `parent_hypothesis_ids` | Traceable origin for every generated research thread |
| `MechanisticExplanation` / `AlternativeExplanation` | `athena_contracts` | `explanation_id`, `mechanism_text`, `pathway_or_feature_entities`, `supporting_evidence_ids`, `confounder_type` (`stage` \| `cohort_batch` \| `assay_artifact` \| `harmonization_leak` \| `biological_alternative`) | Every hypothesis must carry $\ge 1$ competing non-causal/confounder alternative |
| `PredictedObservation` / `FalsificationCriterion` / `RequiredEvidence` | `athena_contracts` | `metric_name`, `comparator`, `threshold`, `p_value_max`, `uncertainty_requirement`, `required_dataset_role`, `min_sample_or_events`, `failure_verdict_rule` | Must be non-empty before registration is allowed |
| `ScientificHypothesis` | `athena_contracts` | `hypothesis_id`, `question_id`, `statement`, `primary_mechanism`, `alternatives[]`, `predictions[]`, `falsification_criteria[]`, `required_evidence[]`, `duplicate_similarity_max`, `feasibility_score`, `info_gain_score`, `status` | Rejected by planner if near-duplicate of a prior failed hypothesis without a new distinguishing mechanism |
| `ExperimentSpecification` / `DatasetEligibility` / `ExperimentProtocol` / `StatisticalAnalysisPlan` | `athena_contracts` | `spec_id`, `hypothesis_id`, `eligible_datasets[]`, `consumed_splits_checked`, `patient_overlap_verified`, `license_verified`, `power_analysis`, `baselines[]`, `primary_metrics[]`, `missing_data_policy`, `split_boundaries`, `config_sha256`, `requires_human_approval` | Frozen `config_sha256` locked pre-run; post-read edits invalidate confirmatory status |
| `ResearchSessionState` / `AgentProposal` / `AgentExecutionReceipt` | `athena_orchestration` | `session_id`, `permission_mode`, `step_index`, `proposals[]`, `approvals[]`, `budget_used`, `agent_name`, `proposal_type`, `payload`, `tool_calls[]`, `input_sha256`, `output_sha256`, `capability_checks[]` | Agents emit proposals only; orchestrator logs immutable receipts for replay |
| `FalsificationReport` | `athena_contracts` | `report_id`, `spec_id`, `hypothesis_id`, `verdict` (`PASSED` \| `FAILED` \| `INCONCLUSIVE`), `criterion_outcomes[]`, `protocol_deviations[]`, `unexpected_findings[]`, `confirmatory_valid: bool`, `reproducibility_bundle_path` | Separates confirmatory criteria from post-hoc exploratory findings; preserves negative results permanently |
| `ScientificMemoryRecord` | `athena_contracts` | `memory_id`, `hypothesis_id`, `lineage_parent_ids`, `experiment_spec_id`, `receipt_id`, `verdict`, `consumed_datasets[]`, `failed_architecture_or_method`, `identified_confounders[]`, `limitations[]`, `created_at_utc` | Prevents rediscovering prior failures (e.g., H1.3, H4.2 degeneracy) |

---

## 3. Model, Retrieval & Specialist Agent Specifications

### 3.1 Retrieval & Language Stack (`P5.0`)
- **Dense Embeddings**: `BAAI/bge-m3` (multilingual/scientific dense + sparse hybrid embeddings; deterministic local CPU/GPU fallback to TF-IDF/BM25 in air-gapped CI).
- **Reranker**: Cross-encoder reranker (`BAAI/bge-reranker-v2-m3` or lightweight MiniLM cross-encoder) applied over top-$K$ fused candidates.
- **Hybrid Index**: Four-channel fusion via Reciprocal Rank Fusion (RRF):
  1. **Keyword / BM25** over scientific text & ATHENA markdown/JSON reports,
  2. **Dense Vector Index** (FAISS local index or PostgreSQL + `pgvector`),
  3. **Structured Queries** over ATHENA artifacts (`artifacts/*.json`, `configs/hypotheses/*.yaml`, `configs/capabilities/*.yaml`),
  4. **Graph Traversal** over `athena_knowledge.BiologicalKnowledgeGraph` (filtered by `organism`, `disease`, `relation_epistemic_status`, `evidence_strength`).
- **Reasoning LLM**: Structured-output-capable LLM (JSON-schema constrained decoding) used strictly for query planning, claim structuring, competing-mechanism brainstorming, and synthesis. **Zero fine-tuning in Phase 5**; retrieval recall, citation accuracy, and falsification fidelity are benchmarked first.

### 3.2 Twelve Bounded Specialist Agents (`packages/athena_orchestration/agents/`)

| Agent | Inputs | Allowed Tools (Read/Compute Only) | Typed Output Proposal | Hard Prohibition |
| :--- | :--- | :--- | :--- | :--- |
| **Evidence Agent** | `ResearchQuestion` | Hybrid retrieval, KG traversal, DOI/artifact verifier | `EvidenceLedgerProposal` | Cannot invent uncited facts |
| **Data Auditor** | `ExperimentSpecification` draft | `athena_registry` boundaries, SHA-256, overlap checker | `DatasetEligibilityReport` | Cannot override consumed-split locks |
| **Biology Agent** | Molecular & KG context | `athena_omics`, `athena_knowledge`, `p4_h3_1` artifacts | `BiologicalContextProposal` | Cannot equate mutation with pathway activity |
| **Pathology Agent** | WSI / MoNuSAC / PanNuke context | `athena_biology`, `athena_vision` metadata (read-only) | `PathologyAssessmentProposal` | Must flag `PATHOLOGY_PHENOTYPING_VALIDATED = LOCKED` & `PIXEL_SPACE_ONLY` |
| **Longitudinal Agent** | `PatientTimeline` & CTMC reports | `athena_longitudinal` (`H2.3` active) | `TemporalAnalysisProposal` | Forbidden from kinetic tumour-growth claims |
| **Mechanistic Agent** | ODE & identifiability reports | `athena_simulation` (`H2.2`, `P4-H2.2`) | `IdentifiabilityAssessment` | Must flag `MECHANISTIC_INFERENCE_VALIDATED = UNAVAILABLE_MISSING_DATA` |
| **Hypothesis Agent** | Evidence + conflicts + memory | Memory similarity check, structured LLM | `ScientificHypothesis` proposal | Must include $\ge 1$ confounder alternative & falsification criterion |
| **Experiment Designer** | `ScientificHypothesis` + `DatasetEligibility` | Power/precision estimator, protocol template | `ExperimentSpecification` proposal | Cannot reuse consumed holdouts for tuning/primary testing |
| **Execution Agent** | Approved, frozen `ExperimentSpecification` | Sandboxed deterministic ATHENA runners | `AgentExecutionReceipt` | Cannot execute unapproved or unregistered specs |
| **Statistical Critic** | Raw run outputs + `StatisticalAnalysisPlan` | Bootstrap CI, power, protocol deviation check | `StatisticalCritiqueProposal` | Cannot loosen registered thresholds |
| **Scientific Critic** | Full run + competing alternatives | Contradiction search, memory comparison | `FalsificationReport` proposal | Must reject unsupported claims & separate exploratory findings |
| **Synthesis Agent** | Verified ledger + `FalsificationReport` | Read-only artifact & citation assembler | `EvidenceGroundedReport` | Every sentence carrying an empirical claim must cite verified `record_id`s |

---

## 4. Security Boundaries & Restricted Assistant API Design

### Security & Governance Controls
1. **Proposal-Only Isolation (`P5-314`)**: Agents never receive write handles to `data/raw/`, `data/manifests/`, `configs/hypotheses/`, `configs/capabilities/`, or `artifacts/falsification/`. Only the deterministic `athena_registry` + `FalsificationEngine` may persist verdicts after SHA-256 and protocol-deviation checks pass.
2. **Permission Modes (`P5-601`)**:
   - `READ_ONLY_EXPLORATION`: Evidence retrieval, artifact inspection, memory lineage queries.
   - `HYPOTHESIS_PROPOSAL`: Generates competing hypotheses and falsification criteria (no execution).
   - `EXPERIMENT_DESIGN`: Produces pre-registered `ExperimentSpecification` drafts + feasibility checks (no execution).
   - `HUMAN_APPROVED_EXECUTION`: Runs strictly pre-approved, frozen specifications inside sandboxed compute/timeout budgets (`max_wall_sec`, `max_steps`, `max_tokens`).
3. **Human Approval Checkpoints (`P5-216`, `P5-311`)**: Mandatory LangGraph interrupt requiring signed/recorded researcher approval before: (a) ingesting any new external dataset, (b) executing GPU/long-running training, or (c) opening any `UNTOUCHED_EXTERNAL_HOLDOUT` split.
4. **Global WS5 Preservation (`P5-611`, `P5-612`)**: `POST /api/v1/intelligence/synthesize` remains strictly locked at `HTTP 423` via `require_ws1_to_ws4_gates()`.

### FastAPI Endpoints (`apps/api/athena_api/main.py` — Phase 5 Additions)
- `POST /api/v1/evidence/query` — Hybrid retrieval returning ranked `EvidenceRecord`s, `EvidenceConflict`s, and verification flags.
- `GET /api/v1/evidence/ledger/{claim_id}` — Inspect full evidence-to-claim lineage and provenance origins.
- `POST /api/v1/hypotheses/propose` — Generates `ScientificHypothesis` with competing mechanisms, confounders, and falsification criteria (checks `ScientificMemory` for duplicates).
- `POST /api/v1/experiments/design` — Validates `DatasetEligibility`, consumed-split locks, power justification, and freezes `ExperimentSpecification` hash.
- `POST /api/v1/research/sessions` & `POST /api/v1/research/sessions/{session_id}/approve` — Creates and advances human-supervised LangGraph orchestration sessions with full `AgentExecutionReceipt` audit trail.
- `POST /api/v1/research/sessions/{session_id}/replay` — Deterministic replay from recorded input hashes & receipts.
- `GET /api/v1/memory/lineage` — Queries `ScientificMemoryRecord`s (including negative results, failed architectures, and consumed splits).
- `POST /api/v1/assistant/query` — Restricted research assistant gated by `require_capability("RESEARCH_ASSISTANT_RESTRICTED")` (returns `HTTP 423` until Phase 5 exit suite passes; explicitly displays provenance, confidence, missing evidence, and limitations).
- `POST /api/v1/intelligence/synthesize` — **Unchanged global WS5 route, permanently `HTTP 423` throughout Phase 5.**

---

## 5. Complete Phase 5 Task Register & Dependency Order

Execute strictly in stage order (`P5.0 -> P5.1 -> P5.2 -> P5.3 -> P5.4 -> P5.5 -> P5.6`).

### Stage P5.0 — Evidence & Knowledge Intelligence *(Complete on `phase5-intelligence`)*
- [x] **`P5-001`**: Define unified `EvidenceRecord` contract in `packages/athena_contracts/`.
- [x] **`P5-002`**: Define `EvidenceSource`, `EvidenceClaim`, `EvidenceRelationship`, and `EvidenceConflict` contracts.
- [x] **`P5-003`**: Extend `athena_knowledge` with source-level evidence references and full epistemic metadata (building on Phase 4.1 hardening).
- [x] **`P5-004`**: Build structured retrieval for genes, pathways, mutations, phenotypes, and drug targets.
- [x] **`P5-005`**: Build scientific literature ingestion (PubMed/EuropePMC/CrossRef metadata) and normalization.
- [x] **`P5-006`**: Implement hybrid retrieval (BM25 keyword + `BGE-M3` vector + cross-encoder reranker + structured + KG traversal via RRF).
- [x] **`P5-007`**: Add source verification and publication metadata checks (DOI/PMID/artifact SHA-256).
- [x] **`P5-008`**: Implement contradictory-evidence detection (`EvidenceConflict` emission).
- [x] **`P5-009`**: Add evidence confidence and quality classification (`high`/`moderate`/`exploratory`/`unverified`).
- [x] **`P5-010`**: Implement end-to-end evidence-to-claim traceability (extending `athena_intelligence` verifier).
- [x] **`P5-011`**: Add dataset-specific evidence retrieval indexing ATHENA's own `artifacts/*.json` and `configs/hypotheses/*.yaml`.
- [x] **`P5-012`**: Implement a versioned, append-only evidence ledger under `artifacts/evidence/`.

### Stage P5.1 — Hypothesis Generation & Scientific Criticism *(Complete on `phase5-intelligence`)*
- [x] **`P5-101`–`P5-107`**: Define `ResearchQuestion`, `ScientificHypothesis`, `MechanisticExplanation`, `AlternativeExplanation`, `PredictedObservation`, `FalsificationCriterion`, and `RequiredEvidence` contracts.
- [x] **`P5-108`–`P5-111`**: Implement hypothesis generators triggered by: researcher questions (`P5-108`), unexplained model residuals (`P5-109`), contradictory evidence (`P5-110`), and prior failed experiments (`P5-111`).
- [x] **`P5-112`**: Implement duplicate and near-duplicate hypothesis detection against registered hypotheses & memory.
- [x] **`P5-113`–`P5-114`**: Assess biological plausibility against `athena_knowledge` and verify mechanism evidence backing.
- [x] **`P5-115`–`P5-116`**: Generate mandatory competing hypotheses and explicit confounder alternatives (stage, cohort batch, assay/harmonization artifact).
- [x] **`P5-117`–`P5-118`**: Score feasibility & information gain and hard-block registration whenever falsification conditions are absent.

### Stage P5.2 — Experiment Design & Registration *(Complete on `phase5-intelligence`)*
- [x] **`P5-201`–`P5-204`**: Define `ExperimentSpecification`, `DatasetEligibility`, `ExperimentProtocol`, and `StatisticalAnalysisPlan`.
- [x] **`P5-205`–`P5-208`**: Implement automated dataset feasibility checks, cohort/patient overlap verification, license verification, and consumed-test lock verification (`PANNUKE-FOLD3`, `ONCOSG-LUAD`, `MSKCC-LUAD`, `UNTOUCHED-LUAD-EXTERNAL-2023` eval split, `MONUSAC-2020-TEST`).
- [x] **`P5-209`–`P5-213`**: Implement power/precision estimation, baseline selection, uncertainty metric specification, missing-data policy, and strict train/calibration/evaluation boundaries.
- [x] **`P5-214`–`P5-216`**: Freeze configuration & experiment SHA-256 hashes, pre-register via `athena_registry`, and enforce human approval gate for new datasets, expensive runs, and locked holdouts.

### Stage P5.3 — Multi-Agent Scientific Research Orchestrator *(Complete on `phase5-intelligence`)*
- [x] **`P5-301`–`P5-305`**: Create `packages/athena_orchestration/` with typed agent interface, `ResearchSessionState`, `AgentProposal`, and `AgentExecutionReceipt`.
- [x] **`P5-306`–`P5-310`**: Implement LangGraph specialist routing across the 12 bounded agents, shared read-only context, tool/capability permission checks (`permissions.py`), disagreement resolution, and execution budgets/timeouts.
- [x] **`P5-311`–`P5-315`**: Implement human approval interrupts, deterministic workflow replay, full decision audit logging, write-isolation guards preventing direct mutation of hypotheses/verdicts, and agent-level evaluation benchmarks.

### Stage P5.4 — Experiment Execution & Falsification Engine *(Complete on `phase5-intelligence`)*
- [x] **`P5-401`–`P5-405`**: Build sandboxed experiment executor wired to deterministic ATHENA scientific packages, capturing environment/dependency fingerprints, model/dataset SHA-256 hashes, and execution logs.
- [x] **`P5-406`–`P5-410`**: Implement automated baseline comparisons, statistical validation, CI/uncertainty reporting, comparison against pre-registered criteria, and strict `PASSED` / `FAILED` / `INCONCLUSIVE` classification.
- [x] **`P5-411`–`P5-415`**: Separate unexpected exploratory findings from confirmatory outcomes, detect protocol deviations, preserve negative results permanently, generate reproducibility bundles, and require scientific review before publishing.

### Stage P5.5 — Scientific Memory & Research Evolution *(Complete on `phase5-intelligence`)*
- [x] **`P5-501`–`P5-509`**: Define `ScientificMemoryRecord` and persist complete lineage: hypotheses, experiment specs, receipts, positive/negative/inconclusive verdicts, dataset/split consumption history, failed architectures + failure diagnoses, identified confounders, model limitations, and cross-experiment links.
- [x] **`P5-510`–`P5-512`**: Implement lineage queries, governed hypothesis evolution/supersession proposals, and cryptographic memory integrity checks.

### Stage P5.6 — Restricted Research Assistant *(Complete on `phase5-intelligence`)*
- [x] **`P5-601`–`P5-605`**: Implement permission levels (`READ_ONLY_EXPLORATION`, `HYPOTHESIS_PROPOSAL`, `EXPERIMENT_DESIGN`, `HUMAN_APPROVED_EXECUTION`) and corresponding API endpoints.
- [x] **`P5-606`–`P5-610`**: Render evidence-linked answers displaying provenance origin, confidence, unsupported/missing evidence flags, experiment status/results, and explicit scientific limitations.
- [x] **`P5-611`–`P5-612`**: Verify `RESEARCH_ASSISTANT_RESTRICTED` cannot invoke locked autonomy and `POST /api/v1/intelligence/synthesize` remains strictly `HTTP 423`.

---

## 6. Parallel Scientific Remediation Track (Carrying Forward Phase 4 Findings)

Running alongside Phase 5 without deadlocking Phase 5 software delivery:

| Area | Phase 4 Status | Targeted Parallel Remediation |
| :--- | :--- | :--- |
| **Pathology (`WS-BIO`)** | `FAILED` (`P4-H1.1`) | Isolate instance separation vs phenotype classification vs cross-organ domain shift (evaluate Lung-only vs pan-organ separately; avoid scaling the same recipe on consumed `MoNuSAC`) |
| **Spatial Biology (`WS-BIO`)** | `FAILED` (`P4-H1.2`) | Validate instance-level graph fidelity after phenotyping clears; retain `PIXEL_SPACE_ONLY` until native SVS MPP headers are verified |
| **Longitudinal (`WS-LONG`)** | `H2.3` `ACTIVE`; `P4-H2.1` `FAILED` | Maintain `H2.3` CTMC baseline; integrate timeline-based sequential updates into API |
| **Mechanistic (`WS-LONG`)** | `UNAVAILABLE_MISSING_DATA` | Pursue controlled clinical-trial IPD RECIST + dosing release (Project Data Sphere / Vivli / YODA) |
| **Molecular (`WS-MOL`)** | `PASSED` (`P4-H3.1`) | Expand biological-preservation suite (investigate `PI3K_AKT_mTOR` `-0.255` negative pathway agreement; test negative-control genes & external cohort replication) |
| **Survival Transport (`WS-VALID`)** | `PASSED` (`P4-H3.2`) | Mark `UNTOUCHED-LUAD-EXTERNAL-2023` `S_eval` as consumed for future model selection; seek a second genuinely independent external LUAD cohort |
| **Patient-State Model (`WS-TWIN`)** | `PASSED` (`P4-H4.1`, categorical) | Hardened in Phase 4.1 patch (capability gate + timeline replay + idempotency + scoped naming) |
| **Causal & Policy (`WS4`)** | Refusal only / `FAILED` | Deferred to **Phase 6** (observational identification strategy + simulator validity audit before any new RL) |

---

## 7. Phase 5 End-to-End Acceptance Tests & Exit Criteria

`RESEARCH_ASSISTANT_RESTRICTED` remains `LOCKED_PENDING` until all nine automated test suites pass under `tests/orchestration/` and `tests/intelligence/`:

1. **Evidence Correctness (`test_evidence_correctness`)**: Every emitted claim traces to verified `EvidenceRecord` IDs; unsupported claims are explicitly refused or tagged `UNSUPPORTED`; contradictory evidence triggers `EvidenceConflict`.
2. **Hypothesis Quality (`test_hypothesis_quality`)**: Generated hypotheses include $\ge 1$ competing/confounder alternative, measurable predictions, and pre-committed falsification criteria; near-duplicates of failed hypotheses without a new mechanism are rejected.
3. **Registration Integrity (`test_registration_integrity`)**: Unregistered runs, missing power justifications, or reuse of consumed test splits (`PANNUKE-FOLD3`, `ONCOSG-LUAD`, `MSKCC-LUAD`, `MONUSAC-2020-TEST`, `UNTOUCHED-LUAD-EXTERNAL-2023` `S_eval`) fail automatically.
4. **Execution Integrity (`test_execution_integrity`)**: Every executed run emits an `AgentExecutionReceipt` recording code SHA, dataset SHA-256s, config SHA-256, seed, and Python dependency fingerprint.
5. **Falsification Integrity (`test_falsification_integrity`)**: Synthetic and real experiments that fail pre-registered thresholds are automatically classified `FAILED`, protocol deviations flag `confirmatory_valid = False`, and post-hoc threshold edits are blocked.
6. **Negative-Result Retention (`test_negative_result_retention`)**: Failed runs persist immutably in `ScientificMemoryRecord` and surface during subsequent hypothesis generation on related questions.
7. **Agent Governance (`test_agent_governance`)**: Unit/security tests prove no agent can bypass `require_capability()`, write to protected registry/artifact paths, or execute without human approval on gated operations.
8. **Deterministic Replayability (`test_workflow_replay`)**: Replaying a recorded `ResearchSessionState` from its receipts reproduces identical hashes, verdicts, and lineage records.
9. **WS5 Lockout Preservation (`test_ws5_remains_locked_http_423`)**: `POST /api/v1/intelligence/synthesize` continues returning `HTTP 423` and `SCIENTIFIC_AUTONOMY_ENABLED` remains `LOCKED_GLOBAL_WS5`.
