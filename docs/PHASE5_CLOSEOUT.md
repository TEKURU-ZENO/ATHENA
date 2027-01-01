# ATHENA Phase 5 Closeout Report
## Evidence-Grounded Scientific Intelligence & Discovery Engine (`P5.0`–`P5.6` + Completion Hardening)

- **Status**: Complete (`P5.0`–`P5.6` + Partial-Task Completion + Empirical Scientific Audits + `v5.0-phase5-closeout`)
- **Preserved Historical Anchors**: `v2.4-research-freeze` (`b314520`), `v3.0-phase3-closeout` (`fa68b5b`), `v4.0-phase4-closeout` (`930b7a3`) — zero Phase 3/4 verdicts modified
- **Global WS5 Gate (`SCIENTIFIC_AUTONOMY_ENABLED`)**: **`LOCKED_GLOBAL_WS5`** (`ws5_unlocked = false`; `POST /api/v1/intelligence/synthesize` permanently returns `HTTP 423`)
- **Active Capability Gates (3 / 9)**: `LONGITUDINAL_STATE_FORECAST_VALIDATED`, `RESEARCH_ASSISTANT_RESTRICTED`, `SURVIVAL_TRANSPORT_VALIDATED`

---

## 1. Phase 5 Workstream Delivery (`P5.0`–`P5.6` + Completion Hardening)

| Stage | Deliverables | Verified Outcome |
| :--- | :--- | :--- |
| **`P5.0`** | `evidence_engine.py`, `sync_p5_literature.py`, `literature_corpus.json`, `evidence_ledger.json`, `evidence_faiss.index` | Live **Europe PMC** sync (`15` verified peer-reviewed landmark records), **`129+` verified records**, persistent **FAISS `IndexFlatIP`** vector index + pluggable cross-encoder reranker (`BAAI/bge-reranker-v2-m3`), SHA-256 hash-chained ledger (`hash_chain_valid = true`, `all_supported_claims_traced = true`). |
| **`P5.1`** | `hypothesis_engine.py`, `p5_sample_hypotheses.json` | 4 hypothesis triggers (question, residual, conflict, prior failure), near-duplicate blocking against prior failures, KG plausibility scoring, mandatory competing + confounder alternatives, hard registration block when unfalsifiable. |
| **`P5.2`** | `experiment_designer.py`, `default_protocol_template.yaml` | Consumed-split locks across all 6 consumed holdouts (`PANNUKE-FOLD3`, `ONCOSG-LUAD`, `MSKCC-LUAD`, `MONUSAC-2020-TEST`, `UNTOUCHED-LUAD-EXTERNAL-2023::S_eval`, `CBIOPORTAL_LUNG_NCI_2022::S_eval`), manifest SHA-256/overlap/license checks, analytical power, canonical `config_sha256`, human approval triggers. |
| **`P5.3`** | `packages/athena_orchestration/`, `agent_manifests.yaml` | Real **LangGraph `StateGraph`** orchestrator (`uses_langgraph = true`), **12/12** bounded specialist agents emitting typed `AgentProposal`s only, write-isolation guards (`ProtectedPathWriteError`), human approval interrupts/resumption, conservative disagreement resolution, deterministic replay (`replay_deterministic_match = true`). |
| **`P5.4`** | `falsification_engine.py`, `p5_exit_verification.json` | Deterministic in-process AND **OS-isolated subprocess sandbox** (`execute_in_isolated_subprocess`), cryptographic `AgentExecutionReceipt`, automatic `PASSED`/`FAILED`/`INCONCLUSIVE` verdicts, protocol-deviation invalidation (`confirmatory_valid = false`), post-hoc tampering refusal (`ProtocolTamperingError`), permanent reproducibility bundles. |
| **`P5.5`** | `scientific_memory.py`, `memory_ledger.json` | SHA-256 hash-chained `ScientificMemoryStore` (**`25`** reconciled records: `11` negative results, `10` passed, `4` blocked/inconclusive, `hash_chain_valid = true`), lineage queries, governed supersession/evolution proposals, tamper detection. |
| **`P5.6`** | `research_assistant.py`, `llm_provider.py`, `main.py`, `apps/web/public/index.html`, `P5-H1.1.yaml`, `RESEARCH_ASSISTANT_RESTRICTED.yaml` | Capability-gated `RestrictedResearchAssistant`, pluggable citation-verified `StructuredLLMProvider` (`DeterministicGroundedProvider`, `GeminiStructuredProvider`, `OpenAICompatibleStructuredProvider`), 4 `PermissionMode` levels, interactive **Phase 5 Web UI Workbench**, clinical refusal (`CLINICAL_DECISION_OUT_OF_AUTHORITY`), permanent `HTTP 423` on global WS5. |

---

## 2. Empirical Parallel-Track & Pre-Flight Audits Completed in Phase 5

1. **`PI3K_AKT_mTOR` Pathway Discrepancy Resolved (`artifacts/p5_h2_1_pi3k_pathway_resolution.json`)**:
   - Diagnosed across `740` TCGA+CPTAC RNA-seq profiles: `PI3K_AKT_mTOR_Pathway` contains 4 activating genes (`PIK3CA`, `AKT1`, `MTOR`, `RPS6KB1`) and 4 inhibitory tumour suppressors (`PTEN`, `STK11`, `TSC1`, `TSC2`; 50% negative signs).
   - Harmonization was **not** the root cause; unsigned ssGSEA mixed opposite regulatory signs (`harmonized unsigned r = 0.1899`), whereas **signed two-tailed ssGSEA (`ES_pos - ES_neg`)** restores strong positive concordance (**`r = 0.5276`**, $\Delta r = +0.3377$, $p = 2.94 \times 10^{-54}$).
2. **Historical Pathology & GDC MPP Metadata Audit (`artifacts/p5_h3_1_pathology_failure_decomposition.json`)**:
   - Audited all `350 / 350` TCGA-LUAD GDC WSI slide metadata records: **`0 / 350`** carry native microns-per-pixel (`MPP`) headers, confirming `PIXEL_SPACE_ONLY` remains mandatory.
   - Documented cross-organ shift, over-segmentation propagation (`SlideGraph r = 0.3191`), and PanNuke Dead-class collapse while strictly preserving `PATHOLOGY_PHENOTYPING_VALIDATED` and `SPATIAL_REPRESENTATION_VALIDATED` as **`LOCKED_SCIENTIFIC_FAILURE`**.
3. **Second Independent External LUAD Cohort Replication (`artifacts/p5_h4_1_second_external_transport_report.json`)**:
   - Acquired public **NCI Sherlock-Lung** (`CBIOPORTAL_LUNG_NCI_2022`, SHA-256 locked in `raw_data_manifest.json`), verified **`0` overlapping patients** with TCGA/CPTAC/OncoSG/MSKCC-2020/MSKCC-2023 (`167` LUAD patients, `51` events; `n_cal = 83 / 28` events, `n_eval = 84 / 23` events).
   - All directional Protocol A-Shrunk metrics succeeded on `S_eval`: `IBS = 0.1625 < KM null 0.1723` ($\Delta = -0.0098$, unadapted `0.1864`), $|\log(O/E)| = 0.0357$ (`23` obs vs `22.19` exp), van Houwelingen slope `0.75` (`95% CI [-0.1403, 1.5812]` containing `1.0`).
   - Honestly classified as **`INCONCLUSIVE_UNDERPOWERED`** (`23 < 60` confirmatory events), and `CBIOPORTAL_LUNG_NCI_2022::S_eval` permanently locked against reuse.
4. **Phase 6 Pre-Flight Causal & Offline RL Validity Audit (`artifacts/p5_h5_1_causal_and_rl_validity_audit.json`)**:
   - Empirically diagnosed `H4.2`/`H4.3` CQL MTD collapse: on the `LV-PKPD-SIMULATOR` prior distribution, `CONST_0.25` achieves mean return `18.0` (`TTP = 262.73d`) vs `MTD = 4.29` (`86.33d`) and `AT50 = 3.75` (`69.07d`), proving that bang-bang behaviour support traps conservative offline RL in MTD collapse.
   - `CAUSAL_ESTIMATION_VALIDATED` (`PARTIAL_REFUSAL_ONLY`) and `POLICY_EVALUATION_VALIDATED` (`LOCKED_SCIENTIFIC_FAILURE`) remain honestly locked pending Phase 6 redesign.
5. **Controlled-Access Clinical Trial Data Protocol (`docs/PHASE5_DATA_ACCESS_PROTOCOL.md`)**:
   - Formalized DUA dataset specification (Project Data Sphere / Vivli / YODA / GENIE BPC) required to unblock `MECHANISTIC_INFERENCE_VALIDATED` (`UNAVAILABLE_MISSING_DATA`); synthetic trajectories remain strictly prohibited.
6. **Release Attestation (`artifacts/reproducibility/v5_0_artifact_attestation.json`)**:
   - SHA-256 cryptographic attestation covering all Phase 5 configs, manifests, ledgers, FAISS metadata, and scientific audit artifacts.

---

## 3. Remaining Externally-Blocked / Phase 6 Scientific Gates (Not Spoofed)

These items cannot be completed purely in software because they require external empirical data, controlled-access clinical trials, or Phase 6 scientific redesign:
- **`PATHOLOGY_PHENOTYPING_VALIDATED` & `SPATIAL_REPRESENTATION_VALIDATED` (`LOCKED_SCIENTIFIC_FAILURE`)**: Requires a fresh non-consumed lung-only pathology benchmark and native SVS `MPP` calibration headers.
- **`MECHANISTIC_INFERENCE_VALIDATED` (`UNAVAILABLE_MISSING_DATA`)**: Requires controlled-access clinical-trial IPD with serial quantitative RECIST diameters + dated systemic drug dosing schedules.
- **`CAUSAL_ESTIMATION_VALIDATED` (`PARTIAL_REFUSAL_ONLY`) & `POLICY_EVALUATION_VALIDATED` (`LOCKED_SCIENTIFIC_FAILURE`)**: Deferred to Phase 6 target-trial emulation + simulator reward/support redesign.
- **`SCIENTIFIC_AUTONOMY_ENABLED` (`LOCKED_GLOBAL_WS5`)**: Permanently locked (`HTTP 423`) until `WS1`, `WS3`, and `WS4` scientific hypotheses independently pass.
- **External Credentials & Infrastructure**: Live cloud LLM calls require user-supplied `GEMINI_API_KEY` or `OPENAI_API_KEY`; GPG commit/tag signing requires user GPG key setup; full-data WSI/PanNuke/MoNuSAC CI requires a self-hosted runner with gitignored binary datasets.
