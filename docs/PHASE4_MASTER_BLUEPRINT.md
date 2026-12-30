# ATHENA Phase 4 — Master Technical Blueprint
## Biological Intelligence, Patient-State Modelling & Evidence-Grounded Research

- **Document Status**: Pre-Implementation Engineering Specification (`v4.0-draft1` — pending Phase 4.0 approval)
- **Immutable Baseline Release**: `v3.0-phase3-closeout` (annotated tag pointing to `main` commit `fa68b5b0083b4ffe2b76d922eb091f43a27718a7`; merging `phase3-ws1` `23596a2c18f578f3d09d08ed36233c41240fa112`)
- **Historical Lineage**: `v2.4-research-freeze` (`b314520`) $\to$ Phase 3 (`v3.0-phase3-closeout`, `fa68b5b`) $\to$ Phase 4
- **Prior Closeout Reference**: [`PHASE3_CLOSEOUT.md`](PHASE3_CLOSEOUT.md)
- **Mission**: *Move ATHENA from a platform that runs separate statistical and biological analyses on oncology cohorts to a platform that builds an uncertainty-aware multi-scale representation of tumour biology, tracks probabilistic patient-state evolution over time, tests mechanistic hypotheses against verifiable evidence, and enforces capability-specific scientific gates.*

> [!IMPORTANT]
> **Three Non-Negotiable Governance Decisions Locked Before Coding**
> 1. **Do not force `H1.4` to pass.** `H1.3` closed as `FAILED` (`mPQ = 0.4112` vs `0.44` target), and `H1.4` (`prerequisite_hypotheses: [H1.3]`) remains governance-blocked (`PrerequisiteNotSatisfiedError`). No Phase 3 status is rewritten; new pathology architectures require a newly registered Phase 4 hypothesis and a genuinely untouched external pathology benchmark.
> 2. **Preserve the two-longitudinal-problem boundary.** `H2.3` (`PASSED`) is a real empirical capability for categorical disease-response transition forecasting (`NLL ratio = 0.6663`, `90.32%` conformal coverage). `H2.1` remains `BLOCKED_MISSING_LONGITUDINAL_DATA` because GDC contains zero serial quantitative tumour-burden measurements; categorical response transitions must never be presented as continuous tumour-growth kinetics.
> 3. **Do not equate scientific intelligence (`WS5` / Phase 5) with an LLM agent.** Global `WS5` (`H5.1`) stays runtime-locked (`ws5_unlocked = false`, HTTP `423`). Any restricted research-assistant workflow introduced later is capability-gated, provenance-bound, and prohibited from claiming autonomous scientific validation.

---

## 1. Phase 3 Evidence Baseline & Capability-Gate Redesign

Phase 3 exposed a critical governance distinction: **scientific failure** (a valid experiment ran and did not support the hypothesis: `H1.1`, `H1.2`, `H1.3`, `H3.1`, `H3.3`, `H4.3`) is fundamentally different from **capability unavailability / data limitation** (the required physical measurement does not exist in accessible cohorts: `H2.1`).

Making every downstream research capability depend on a single monolithic `WS1 & WS2 & WS3 & WS4` boolean turns governance into a deadlock without making individual components safer. Phase 4 preserves the monolithic Phase 3 `WS5` gate unchanged and adds a **capability-specific evidence gate layer** in `packages/athena_registry/`.

### Phase 3 Baseline Capability Matrix (Frozen Entry State at `v3.0-phase3-closeout`)

| Capability Gate ID | Entry Status (at `fa68b5b`) | Failure / Availability Class | Governing Evidence & Measured Baseline | Permitted Output Claims at Entry |
| :--- | :--- | :--- | :--- | :--- |
| `LONGITUDINAL_STATE_FORECAST_VALIDATED` | **`READY_FOR_ACTIVATION`** | Empirical pass (`H2.3`) | [`h2_3_longitudinal_report.json`](../artifacts/h2_3_longitudinal_report.json): CTMC held-out NLL ratio `0.6663` vs persistence (`n_fit=231`, `n_test=99`), 90% conformal coverage `90.32%` (`abs_err=0.0032`), `0` unidentified rate point estimates | Categorical disease-response transition probabilities + calibrated conformal sets only; **no** tumour-growth kinetics |
| `PATHOLOGY_PHENOTYPING_VALIDATED` | **`LOCKED_SCIENTIFIC_FAILURE`** | Scientific failure (`H1.2`, `H1.3`) | [`h1_3_report.json`](../artifacts/h1_3_report.json): PanNuke locked Fold3 `mPQ = 0.4112` (target `>= 0.44`; `Dead PQ = 0.073`) | Research prototype features only; no validated multi-class phenotyping claims |
| `SPATIAL_REPRESENTATION_VALIDATED` | **`LOCKED_SCIENTIFIC_FAILURE`** | Scientific failure (`H1.1`, `H1.3`) & uncalibrated MPP | [`h1_1_report.json`](../artifacts/h1_1_report.json) (`C = 0.4938`), [`ws1_dataset_measurement_contract.json`](../artifacts/ws1_dataset_measurement_contract.json) (`tiles_with_verified_mpp = 0`) | Pixel-space exploratory descriptors only; physical micrometer ($\mu\text{m}$ / $\mu\text{m}^2$) claims prohibited |
| `MECHANISTIC_INFERENCE_VALIDATED` | **`UNAVAILABLE_MISSING_DATA`** | Data limitation (`H2.1`) + identifiability bound (`H2.2`) | [`longitudinal_feasibility_audit.json`](../artifacts/longitudinal_feasibility_audit.json) (`0` usable patients), [`h2_2_identifiability.json`](../artifacts/h2_2_identifiability.json) (`rank = 2/7`, `FIM cond = 8.22e24`, `0/7` identifiable) | Explicitly labelled `PRIOR_HEURISTIC` / `SIMULATED_MECHANISTIC` forward simulation only |
| `SURVIVAL_TRANSPORT_VALIDATED` | **`LOCKED_SCIENTIFIC_FAILURE`** | Scientific failure (`H3.1`, `H3.3`) | [`h3_3_transport_report.json`](../artifacts/h3_3_transport_report.json): IBS beats KM null on MSKCC (`0.0428 < 0.0464`) & OncoSG (`0.1380 < 0.1698`), but OncoSG van Houwelingen slope `2.004` (`95% CI [1.284, 2.976]`) excludes `1.0` | Internal CV benchmarks + historical reference diagnostics only; no external clinical calibration claim |
| `CAUSAL_ESTIMATION_VALIDATED` | **`PARTIAL_REFUSAL_ONLY`** | Refusal pass (`H4.1`); no supported effect estimation yet | [`h4_1_causal_gating_report.json`](../artifacts/h4_1_causal_gating_report.json): `0` unblocked violations, `5/5` probes refused (`overlap` + $\Gamma^* \le 1.05$) | Refusal-gated synthetic diagnostics only; no supported observational treatment-effect claims |
| `POLICY_EVALUATION_VALIDATED` | **`LOCKED_SCIENTIFIC_FAILURE`** | Scientific failure (`H4.3`; `H4.2` degenerate) | [`h4_3_policy_report.json`](../artifacts/h4_3_policy_report.json): `0/6` settings pass guarded stability + return margin (`best return 14.03` vs constant `0.25` dose `19.45`, abstention `0.5567`) | Simulator-only negative benchmark (`SIMULATOR_TRAINED`); zero clinical dosing claims |
| `RESEARCH_ASSISTANT_RESTRICTED` | **`LOCKED_PENDING_P5`** | Software architecture not yet built | `athena_intelligence` enforces `Claim`/`Evidence` verification | No unrestricted reasoning; advisory evidence retrieval only once Phase 5.0 passes |
| `SCIENTIFIC_AUTONOMY_ENABLED` | **`LOCKED_GLOBAL_WS5`** | Global Phase 3 lockout (`H5.1`) | `evaluate_workstream_gates()['ws5_unlocked'] == False` | Hard HTTP `423` / `WorkstreamGateLockedError` preserved |

---

## 2. Phase 4 System Architecture & Repository Evolution

Phase 4 organizes work into **five focused scientific workstreams** (`WS-BIO`, `WS-LONG`, `WS-MOL`, `WS-TWIN`, `WS-VALID`) governed by an upgraded `athena_registry` capability-gate engine and immutable six-origin provenance (`OBSERVED_EXTERNAL`, `DERIVED_FROM_OBSERVED`, `PRIOR_HEURISTIC`, `INFERRED_MECHANISTIC`, `SIMULATED_MECHANISTIC`, `SIMULATOR_TRAINED`).

### Architecture & Stage Dependency Graph

```mermaid
flowchart TD
    P40["P4.0: Scientific Reset, Capability Gates, Consumed-Split Locks & CI"]
    P41["P4.1 (WS-BIO): Multi-Task Pathology, Rare-Class Dead Fix, MPP & SlideGraph"]
    P42["P4.2 (WS-LONG): Generalized PatientTimeline, State Estimation, Data Study & Reduced ODE"]
    P43["P4.3 (WS-MOL): Multi-Assay Omics (RNA/Mut/CNV), Pathway Inference & Typed Knowledge Graph"]
    P44["P4.4 (WS-TWIN): Probabilistic Patient-State Twin p(z_t, theta | E_1:t) & Forecast Ledger"]
    P4V["WS-VALID: Untouched External Validation, Transportability & Calibration Governance"]
    P5["Phase 5 (Downstream): Evidence-Grounded Scientific Intelligence & Falsification Engine"]
    P6["Phase 6 (Downstream): Causal Estimation & Simulator-Audited Policy Research"]
    P78["Phase 7-8 (Downstream): Unified Research Observatory & Independent Publications"]

    P40 --> P41
    P40 --> P42
    P40 --> P43
    P40 --> P4V
    P41 --> P44
    P42 --> P44
    P43 --> P44
    P4V --> P44
    P44 --> P5
    P42 --> P6
    P44 --> P6
    P5 --> P78
    P6 --> P78
```

### Repository & Package Evolution Plan

No scratch rewrite is permitted. Every existing package under `packages/` retains backward compatibility with the Phase 3 verification suite (`149 passed, 2 skipped` at `fa68b5b`) while adding cleanly bounded Phase 4 modules:

| Package / Directory | Current State (`v3.0-phase3-closeout`) | Phase 4 Additions & Responsibilities |
| :--- | :--- | :--- |
| `packages/athena_contracts/` | 6-origin `ProvenanceOrigin`, `PatientRecord`, `IdentifiabilityReport`, `HypothesisSpec` | Add `CapabilityGateSpec`, `CapabilityGateStatus`, `FailureClass` (`SCIENTIFIC_FAILURE` vs `DATA_UNAVAILABILITY`), `SlideGraph`, `PatientTimeline`, `MolecularAssayStatus` (6-state missingness), `PatientStateEstimate`, `ForecastVerificationRecord` |
| `packages/athena_registry/` | Workstream gates (`WS1`–`WS5`), supersession, `verify_prerequisites`, SHA-256 boundary checks | Add `evaluate_capability_gates()`, `require_capability(cap_id)`, consumed-split registry enforcement (`HISTORICAL_CONSUMED_TEST` lock), mandatory power/precision check on new Phase 4 hypothesis registration |
| `packages/athena_biology/` *(New in P4.0/4.1)* | — | Shared biological ontology & measurement semantics: canonical cell-phenotype taxonomy mapping (PanNuke $\leftrightarrow$ external benchmarks), physical unit guards (`PIXEL_SPACE` vs `MICRON_CALIBRATED`), standardized tissue compartment enum |
| `packages/athena_data/` | GDC TCGA/CPTAC, OncoSG, MSKCC, MoNuSeg, PanNuke | Add versioned loaders for untouched external pathology benchmark (`P4.1D`), RNA/CNV assay ingestion (`P4.3A`), untouched external LUAD clinical cohort (`WS-VALID`), and longitudinal cohort feasibility audit script (`P4.2D`) |
| `packages/athena_vision/` | Classical Otsu/Watershed, ResNet34 U-Net (`H1.2`/`H1.3`), Delaunay graphs, Macenko/Vahadane | Add dual-task HoVer-Net H/V distance-map head, StarDist/Cellpose/boundary-center ablations (`P4.1A`), multi-task compartment + phenotype heads (`P4.1B`), rare-class `Dead` sampling/loss (`P4.1C`), native SVS MPP calibration (`P4.1F`), `SlideGraph` builder (`P4.1G`) |
| `packages/athena_longitudinal/` | 5-state CTMC (`H2.3`) + 3-tier identifiability audit (`H2.2`) | Add covariate-conditioned CTMC, semi-Markov, HMM, and Bayesian state estimators (`P4.2A`/`P4.2C`); `PatientTimeline` builder (`P4.2B`); reduced-parameter ODE identifiability suite (`P4.2E`) |
| `packages/athena_omics/` | 20 binary driver genes $\to$ 8 binary pathway fractions | Add multi-assay container (RNA-seq TPM/log2, somatic mutations, CNV), ssGSEA/pathway activity inference (`P4.3B`), cross-cohort batch harmonization, 6-state molecular missingness/uncertainty tracking (`P4.3D`) |
| `packages/athena_knowledge/` | Static 10-gene `BIOMEDICAL_KNOWLEDGE_SUBSTRATE` dict | Upgrade to typed, versioned, provenance-bearing biological knowledge graph (`Entity`, `Edge` with `source`, `provenance`, `confidence`, `version`, `context`) spanning genes, proteins, mutations, pathways, cell phenotypes, compartments, drug targets (`P4.3C`) |
| `packages/athena_twin/` | Static `PatientRecord` + `PRIOR_HEURISTIC` simulator setup | Build probabilistic `PatientStateTwin` maintaining versioned posterior $p(z_t, \theta \mid E_{1:t})$, event-driven `StateUpdateEngine`, modality-aware model selection, explicit abstention, and online forecast verification ledger (`P4.4A`–`P4.4E`) |
| `packages/athena_multimodal/` | Cross-attention / meta-Cox survival fusion | Consume validated `WS-BIO` + `WS-MOL` representations only after their capability gates clear; modality-dropout-aware patient embedding |
| `packages/athena_simulation/` | 7-parameter Lotka–Volterra + 2-compartment PK/PD ODE | Add reduced 2–3 parameter aggregate growth/response model family with Bayesian model comparison & identifiability schedules (`P4.2E`) |
| `packages/athena_causal/` & `athena_rl/` | Positivity/$\Gamma^*$ refusal gate (`H4.1`), CQL degeneracy sweep (`H4.2`/`H4.3`) | Preserve Phase 3 artifacts; defer new policy sweeps until Phase 6 simulator validity audit |
| `packages/athena_intelligence/` | Evidence-traced `Claim`/`Evidence` verifier under `WS5` lock | Preserve global `WS5` lock; Phase 5 extends with retrieval, hypothesis planner, falsification engine, and `packages/athena_orchestration/` |
| `configs/capabilities/` *(New in P4.0)* | — | Declarative YAML definitions for all 9 capability gates (`required_hypotheses`, `required_tests`, `permitted_claims`, `failure_class`) |
| `.github/workflows/ci.yml` *(New in P4.0)* | No hosted CI runs existed at `fa68b5b` | Automated `pytest` + manifest-integrity + governance-gate verification on push/PR so test passes are independently observable on GitHub |

---

## 3. Data Strategy & Consumed-Split Governance (`P4-004`)

A central lesson from Phase 3 is **test-set exhaustion**. Once a dataset split has been read by an experiment, selecting a subsequent architecture or hyperparameter in response to that reading converts the split into a development set. Phase 4 enforces an explicit dataset consumption ledger in `athena_registry`.

### 3.1 Immutable Consumed / Historical Reference Inventory (Exact SHA-256 Anchor)

| Dataset ID | Manifest Source Name | SHA-256 Digest (`raw_data_manifest.json`) | Consumption History | Phase 4 Role & Hard Restriction |
| :--- | :--- | :--- | :--- | :--- |
| `PANNUKE-FOLD3` | `PANNUKE_FOLD3_PARQUET` (`2,722` patches) | `5684f09517e81ff18e570608a54741e4e6715a93cbe08e32dbec3d60513457a0` | Read twice (`H1.2`, `H1.3`) | **`HISTORICAL_FROZEN_REFERENCE`** — prohibited as a primary acceptance test for new Phase 4 pathology architectures; regression tracking only |
| `ONCOSG-LUAD` | `CBIOPORTAL_ONCOSG_LUAD_2020` (`n=302`) | `d99218ada87ff7b8e164133b8883ef6acf1e2241912f82d07753dbff27f7ea9c` | Evaluated in Phase 2.4, `H3.1`, `H3.3` | **`HISTORICAL_FROZEN_REFERENCE`** — zero tuning or model selection permitted |
| `MSKCC-LUAD` | `CBIOPORTAL_MSKCC_LUAD_2020` (`n=604`) | `5454afdfb2ada8720e67877744759a825ac92d64c2c4ffcce7a69f12fb9d24b5` | Evaluated in Phase 2.4, `H3.1`, `H3.3` | **`HISTORICAL_FROZEN_REFERENCE`** — zero tuning or model selection permitted |
| `TCGA-LUAD` / `CPTAC-LUAD` | `NCI_GDC_TCGA_LUAD_STRICT` (`350`), `NCI_GDC_CPTAC3_LUNG_STRICT` (`339`) | `a9925603...` / `5aa8b529...` | Multiple CV experiments (Phases 2–3) | **`CALIBRATION_CV`** — internal development & nested CV only; never claimed as external validation |
| `TCGA-LUAD-WSI-DENSE` | `NCI_GDC_REAL_WSI_FULLRES_TILES_PNG` (`4,056` tiles, `169` slides) | `737561226ef36176c588553f639957dd871fa479d32896897ce568daade3bb5e` | Used in `H1.1`–`H1.3`; `0` verified MPP | **`CALIBRATION_CV` (`PIXEL_SPACE_ONLY`)** — physical units forbidden until native SVS MPP headers are verified |
| `GDC-LONGITUDINAL-FOLLOWUPS` | `NCI_GDC_LONGITUDINAL_FOLLOWUPS` (`689` cases) | `66dfebea962cb553dd2840dfc149e9c0159e0e7010f000a7aad096a5c6cc385f` | `H2.3` (`231` fit / `99` held-out patients) | **`CALIBRATION_CV` (`CATEGORICAL_RESPONSE_ONLY`)** — patient split locked (`split_seed=20261225`); cannot support continuous ODE fitting |

### 3.2 New Dataset Acquisition Strategy (Mandatory Pre-Registration Before Evaluation)

| Domain | Target Role | Candidate Sources | Hard Admission Criteria |
| :--- | :--- | :--- | :--- |
| **WS-BIO (`P4.1D`)** Independent Multi-Class Pathology | `UNTOUCHED_EXTERNAL_HOLDOUT` | CoNIC / Lizard (colon nuclei, 6 classes), NuCLS (breast, pathologist-corrected multi-class), or independent lung pathology cohort with nuclear + compartment labels | Explicit ontology harmonization map to canonical classes in `athena_biology`, strict patient/slide disjointness from PanNuke & MoNuSeg, verified license/DUA, SHA-256 frozen **before** training any Phase 4 model |
| **WS-BIO (`P4.1F`)** Native MPP Calibration | `DERIVED_FROM_OBSERVED` Calibration Verification | Native GDC TCGA-LUAD SVS TIFF header queries (`aperio.MPP`, `openslide.mpp-x/y`, level downsamples) | Unit-tested coordinate conversion against synthetic scale targets + cross-slide scale consistency audit; fallback remains explicit `PIXEL_SPACE_ONLY` |
| **WS-LONG (`P4.2D`)** Quantitative Longitudinal Burden | Feasibility & Linkage Study (pre-ODE) | TCIA RIDER Lung CT, QIN-LungCT, NSCLC-Radiomics longitudinal subsets, or public clinical-trial IPD RECIST/ctDNA releases | Must verify $N \ge 30$ patients, $\ge 3$ dated quantitative lesion/burden scans, explicit treatment start/stop dates + dose/regimen, measurement uncertainty bounds, and patient-level train/test split; otherwise `MECHANISTIC_INFERENCE_VALIDATED` stays `UNAVAILABLE_MISSING_DATA` |
| **WS-MOL (`P4.3A`)** Multi-Assay Molecular | `CALIBRATION_CV` + External Molecular Validation | GDC TCGA-LUAD & CPTAC-3 STAR-Counts RNA-seq + GISTIC/segment CNV + cBioPortal/GEO independent LUAD expression cohort | Assay-level metadata, QC flags, batch-effect audit, and explicit 6-state missingness encoding; zero imputation across unprofiled patients |
| **WS-VALID** Untouched LUAD Clinical Transport | `UNTOUCHED_EXTERNAL_HOLDOUT` | Independent public LUAD survival cohort not previously queried in Phases 2–3 (e.g., TRACERx/GEO/cBioPortal non-OncoSG/non-MSKCC LUAD study with $\ge 60$ events for slope power) | Power calculation verifying $\ge 60$ evaluation events so calibration slope 95% CI width is estimable; SHA-256 locked before running shrunk slope transport (`H3.4` successor) |

---

## 4. Detailed Model Designs & Technical Specifications (P4.0 – P4.4)

### 4.0 Stage P4.0 — Scientific Reset, Capability Gates & Governance Hardening

- **Deliverable Documentation Suite** (`P4-002`):
  - `docs/PHASE4_RESEARCH_CHARTER.md` (mission, locked decisions, scientific failure vs data-unavailability doctrine)
  - `docs/PHASE4_ARCHITECTURE.md` (package contracts, capability-gate topology, dataflow diagrams)
  - `docs/PHASE4_DATA_STRATEGY.md` (consumed-split locks, acquisition protocols, licensing & SHA-256 governance)
  - `docs/PHASE4_VALIDATION_POLICY.md` (mandatory power/precision justification, locked-test single-read policy, paired uncertainty intervals)
  - `docs/PHASE4_EXIT_CRITERIA.md` (machine-checkable exit gates per stage P4.0–P4.4)
- **Capability Gate Engine (`P4-003`)**:
  - `CapabilityGateSpec` in `athena_contracts`: `capability_id`, `status` (`ACTIVE`, `LOCKED_SCIENTIFIC_FAILURE`, `UNAVAILABLE_MISSING_DATA`, `PARTIAL_REFUSAL_ONLY`, `LOCKED_PENDING`), `required_hypotheses`, `required_tests`, `permitted_claims`, `prohibited_claims`, `evidence_artifacts`.
  - `evaluate_capability_gates()` and `require_capability(capability_id)` in `athena_registry` exposed via `GET /api/v1/capabilities` in `apps/api`.
  - **Backward compatibility**: `evaluate_workstream_gates()` and `require_ws1_to_ws4_gates()` remain untouched and continue enforcing the global `WS5` HTTP `423` lockout.
- **Hypothesis Pre-Registration Guard (`P4-002` / `P4-004`)**:
  - Every new Phase 4 hypothesis YAML (`P4-H1.x`–`P4-H4.x`) must include: `builds_on`, `uses_new_dataset`, `consumed_splits_acknowledged`, `power_or_precision_justification`, `locked_evaluation_protocol`, and `failure_interpretation`.
- **Hosted CI (`P4-001`)**:
  - `.github/workflows/ci.yml` running `pytest -p no:langsmith -p no:logfire` on push/PR so test verification is independently visible in GitHub Actions.

---

### 4.1 Stage P4.1 (`WS-BIO`) — Multi-Scale Biological Representation

#### P4.1A — Segmentation & Instance-Separation Architecture Comparison
Retain the Phase 3 ResNet34 U-Net (`H1.3`, locked Fold3 `mPQ = 0.4112`) as the frozen baseline. Benchmark controlled architectural alternatives on identical training/validation splits (never reading Fold3 for selection):

| Candidate Architecture | Instance Separation Mechanism | Hypothesis Being Tested |
| :--- | :--- | :--- |
| **Baseline (`H1.3`)** | Single normalized distance transform + marker watershed | Frozen Phase 3 reference |
| **HoVer-Net Dual-Task** | Dedicated horizontal & vertical center-of-mass gradient maps ($HV$ branch) + Sobel edge energy watershed | Tests `H1.3`'s primary architectural diagnosis: resolving touching/clustered nuclei |
| **StarDist-Style** | Star-convex radial distance regression ($N=32$ rays) + object probability NMS | Tests shape-prior separation on overlapping round/oval tumour & lymphocyte nuclei |
| **Cellpose-Style Flow** | 2D spatial gradient flow tracking toward nuclear center | Tests irregular/elongated stromal & necrotic nuclear geometries |
| **Boundary + Center U-Net** | Explicit 3-class pixel head (background / interior / boundary) + centroid heatmap | Lightweight ablation isolating boundary supervision alone |
| **Hybrid / ViT Encoder (Optional)** | Pretrained pathology/vision transformer backbone (`PRETRAINING_EXTERNAL` declared) | Evaluated **only** if compute budget & validation gain justify complexity over CNN dual-task |

#### P4.1B — Shared-Encoder Multi-Task Biological Network (Ablated Head-by-Head)
```text
H&E Tile (256x256, stain-consistency regularized)
   └── Shared Visual Encoder
         ├── Head 1: Nuclear Detection (binary FG/BG)
         ├── Head 2: Instance Separation (H/V maps or radial/flow)
         ├── Head 3: 5-Class Phenotype Classification + Calibrated Confidence (Temp-Scaled)
         ├── Head 4: Tissue Compartment Segmentation (Tumour / Stroma / Immune / Necrosis) [Ablated]
         └── Head 5: Nuclear Boundary / Local Tissue Context [Ablated]
```
Every added loss term (binary Dice+BCE, $HV$ MSE+grad-MSE, class-balanced focal phenotype loss, boundary loss, compartment loss, stain-perturbation consistency loss) must be **registered and ablated incrementally** on validation folds before freezing.

#### P4.1C — Rare-Class (`Dead` Nuclei) Remediation Protocol
In `H1.3`, `Dead` nuclei represent ~1.5% of PanNuke instances (`967 / 63,218` in Fold1) and achieved `PQ = 0.073`. Investigate systematically:
1. Patch-level class-balanced oversampling + effective-number class-balanced focal loss.
2. Hard-negative / hard-example mining across necrotic/pyknotic borders.
3. Annotation-consistency & boundary-ambiguity audit (measuring whether `Dead` errors are localization misses vs `Dead` $\leftrightarrow$ `Neoplastic`/`Connective` confusions).
4. Classwise Expected Calibration Error (ECE) and per-tissue-type breakdown so gains are not artifacts of overfitting one organ.

#### P4.1D–P4.1G — External Validation, Adaptive Sampling, MPP Calibration & `SlideGraph`
- **External Validation (`P4.1D`)**: Lock an untouched external multi-class nuclei benchmark (harmonized ontology, slide/patient disjoint) **before** training; report macro `mPQ`, per-class `PQ`, `AJI`, multiclass F1, and classwise ECE with slide-level bootstrap 95% CIs.
- **3-Level Spatial Descriptors (`P4.1E`)**:
  - *Cell level*: calibrated phenotype probabilities, morphology, detection confidence.
  - *Neighbourhood level*: k-NN / radius-pruned local composition, tumour–immune contact, tumour–stroma interface, immune infiltration/exclusion indices.
  - *Slide level*: compartment proportions, spatial entropy/heterogeneity, within-slide sampling variance via adaptive tile count estimation (replacing fixed 24-tile assumption with precision-targeted variance bounds).
- **Physical Calibration (`P4.1F`)**: Native SVS/TIFF MPP extractor, downsample-level check, coordinate transform to $\mu\text{m}$ with synthetic unit-test targets; retain explicit `unit_space = "PIXEL_SPACE_ONLY"` whenever MPP is unverified.
- **Typed `SlideGraph` Contract (`P4.1G`)**:
  ```text
  SlideGraph
  ├── slide_metadata       (slide_id, patient_key, mpp_status, unit_space, n_tiles_sampled, sampling_se)
  ├── tissue_compartments  (compartment_id, label, area, confidence)
  ├── cell_nodes[]         (node_id, phenotype, probs[5], confidence, x, y, morphology, compartment_id)
  ├── spatial_edges[]      (src_id, dst_id, distance, unit_space, interaction_type, confidence)
  └── aggregated_descriptors (descriptors, bootstrap_ci95, provenance_origin=DERIVED_FROM_OBSERVED)
  ```
  *Rule*: Validate node phenotype accuracy and edge biological agreement against ground truth **before** fitting GraphSAGE / GAT / Heterogeneous GNN encoders.

---

### 4.2 Stage P4.2 (`WS-LONG`) — Longitudinal Patient-State Intelligence

Builds directly on `H2.3` (`PASSED`) without conflating categorical state transitions with tumour-volume kinetics:

- **P4.2A — Generalized Transition Models**: Extend `packages/athena_longitudinal/` beyond homogeneous 5-state CTMC (`CR`, `TF`, `WT`, `PD`, `DEATH`) to support:
  - Covariate-modulated transition intensities $q_{ij}(t \mid x_p, u_p(t)) = q_{ij}^{(0)} \exp(\beta_{ij}^\top x_p + \gamma_{ij} u_p(t))$ (stage, mutation profile, time-varying treatment exposure where dated).
  - Competing risks (`DEATH` vs `PD` vs `WT`), irregular follow-up gaps (`3`–`1603` days), cohort-specific transition patterns (`TCGA` vs `CPTAC`), and explicit missingness handling (never recoding `Unknown`/`Not Reported`).
- **P4.2B — Typed `PatientTimeline` Contract**:
  ```text
  PatientTimeline
  ├── baseline_clinical_state
  ├── follow_up_observations[]  (day, value, measurement_semantics, uncertainty, provenance)
  ├── disease_response_state[]  (dated categorical states)
  ├── treatment_exposure[]      (agent, start_day, end_day, dose_known_flag, provenance)
  ├── molecular_measurements[]  (dated assay records)
  ├── imaging_measurements[]    (dated WSI / radiology records)
  ├── missingness_history[]     (explicit missingness reasons per timepoint)
  └── provenance_timeline[]     (manifest SHA-256 + origin per event)
  ```
- **P4.2C — Probabilistic State Estimation Comparison**: Benchmark four estimators strictly against the frozen `H2.3` CTMC baseline (`NLL ratio = 0.6663`, `conformal abs error = 0.0032`) on patient-disjoint folds:
  1. Covariate-conditioned CTMC (Cox-Markov intensities)
  2. Bayesian hierarchical CTMC (posterior predictive transitions + interval width filtering)
  3. Continuous-time Hidden Markov Model (CT-HMM, explicitly modelling noisy/misclassified categorical observations)
  4. Semi-Markov / Weibull sojourn model (testing whether time-in-state alters hazard of progression/remission)
- **P4.2D — Quantitative Longitudinal Cohort Feasibility & Linkage Study**: Formal dataset-audit report (not an ODE training run) evaluating TCIA RIDER Lung CT, QIN-LungCT, NSCLC-Radiomics longitudinal subsets, and clinical-trial IPD RECIST/ctDNA repositories against the 6-point `H2.1` admission gate ($N \ge 30$, $\ge 3$ dated scans, dosing dates, uncertainty bounds).
- **P4.2E — Reduced-Parameter Mechanistic ODE Redesign**: Guided by `H2.2`'s finding (`rank = 2` for `7` parameters at annual spacing), design a parsimonious hierarchy in `athena_simulation`:
  - **Tier-1 Minimal Model (2–3 parameters)**: Aggregate net growth rate $g$, treatment-associated kill/suppression $\kappa$, carrying capacity or baseline scale $B_0$.
  - **Tier-2 Resistance Extension**: Introduce sensitive/resistant subpopulations **only** when Bayesian model comparison (WAIC/LOO-CV) and 3-tier `IdentifiabilityReport` prove the observation cadence supports structural + practical identifiability.

---

### 4.3 Stage P4.3 (`WS-MOL`) — Molecular & Pathway Intelligence

- **P4.3A — Multi-Assay Molecular Data Architecture**: Extend `packages/athena_omics/` beyond 20 binary somatic mutations to ingest and harmonize:
  - Continuous RNA-seq expression (log2-TPM / variance-stabilized counts),
  - Somatic driver & TMB profiles,
  - Copy-number alterations (GISTIC2 / segment log2 ratios),
  - Molecular subtypes & assay QC metadata, with fold-internal cross-cohort batch harmonization (ComBat / empirical Bayes strictly fit on training folds).
- **P4.3B — Traceable Pathway Activity Inference**:
  - Replace binary mutated-gene fractions with assay-grounded pathway scoring: single-sample GSEA (ssGSEA/GSVA) on Reactome/MSigDB Hallmark gene sets, linear footprint pathway activity inference (PROGENy-style), and explicit mutation-to-pathway annotation.
  - **Hard semantic rule**: Somatic mutation presence (`OBSERVED_EXTERNAL`) and inferred transcriptional pathway activity (`DERIVED_FROM_OBSERVED`) are stored as separate fields—a mutation never implies pathway activation without expression evidence.
- **P4.3C — Provenance-Bearing Biological Knowledge Graph (`athena_knowledge`)**:
  - Replace the static 10-gene dictionary with a schema-validated typed graph over `Gene`, `Protein`, `Mutation`, `Pathway`, `CellPhenotype`, `TissueCompartment`, `DrugTarget`, and `ExperimentalEvidence`.
  - Every edge requires: `relation_type`, `source_db` (e.g., Reactome/OncoKB/CIViC/literature PMID), `provenance_origin`, `evidence_strength`, `version`, and `biological_context` (e.g., `LUAD`).
- **P4.3D — Six-State Molecular Missingness & Uncertainty Taxonomy**:
  Every molecular readout in `athena_contracts.MolecularAssayStatus` explicitly distinguishes:
  1. `NOT_MEASURED` (assay never run for patient)
  2. `BELOW_DETECTION` (measured, below limit of detection / zero reads)
  3. `LOW_QUALITY_ASSAY` (failed QC threshold)
  4. `MISSING_DATA_ACCESS` (restricted / unavailable in source manifest)
  5. `PATIENT_ABSENT` (confirmed wild-type / absent on sequenced panel)
  6. `INFERRED_PATHWAY_ACTIVITY` (derived score carrying bootstrap/SE uncertainty)

---

### 4.4 Stage P4.4 (`WS-TWIN`) — Probabilistic Patient-State Twin

Moves `packages/athena_twin/` from a static `PatientRecord` + heuristic simulator wrapper to a **continuously versioned, evidence-conditioned probabilistic state model**:

$$p(z_t, \theta \mid E_{1:t})$$

where $z_t$ is the patient's latent biological state at time $t$, $\theta$ are model parameters (strictly tagged `INFERRED_MECHANISTIC` vs `PRIOR_HEURISTIC`), and $E_{1:t}$ is the admissible, provenance-verified evidence timeline up to time $t$.

- **P4.4A — Versioned Patient State Schema (`PatientStateEstimate`)**:
  - Sub-states: `clinical_state`, `molecular_state`, `pathology_state`, `longitudinal_response_state`, `mechanistic_latent_state` (nullable/prior-flagged unless `MECHANISTIC_INFERENCE_VALIDATED` is active).
  - Meta-fields: `state_version`, `timestamp_day`, `evidence_freshness_days`, `available_modalities`, `missing_modalities`, `uncertainty_summary`, `capability_gates_active`.
- **P4.4B — Immutable `StateUpdateEngine`**:
  On each new evidence packet $e_{t'}$:
  1. Verify patient ID, monotonic/valid timestamp, measurement semantics, and manifest provenance.
  2. Route $e_{t'}$ strictly to the state dimensions authorized to consume that modality.
  3. Compute posterior state update (e.g., Bayesian CTMC/HMM filtering for categorical follow-ups; modality-conditioned survival/risk refresh for new molecular/pathology evidence).
  4. Record forecast-vs-observed residual against the prior forecast made before $t'$.
  5. Emit a new immutable `PatientStateEstimate` version; never mutate historical state snapshots.
- **P4.4C — Modality-Aware Inference & Model Selection**:
  - Explicitly select the highest-evidence validated sub-model matching the patient's observed modality subset (e.g., Clinical-only, Clinical+Longitudinal, Clinical+Molecular, Clinical+Pathology+Molecular) instead of imputing missing WSI or RNA-seq.
- **P4.4D — Abstention & Out-of-Distribution Guards**:
  - Every forecast returns posterior intervals, model disagreement, data-sufficiency score, OOD warning, and attributing evidence IDs.
  - Whenever evidence is below minimum sufficiency or outside support, the twin explicitly **abstains** (`abstained = true`, `estimate = None`, `abstention_reason = ...`).
- **P4.4E — Online Forecast Verification Ledger**:
  - Persists paired `(prior_forecast, subsequent_observation)` records computing rolling log-loss, calibration, conformal coverage, state-transition accuracy, drift alerts, and failure modes.

---

## 5. Pre-Registered Phase 4 Acceptance Criteria & Falsification Gates

Every Phase 4 hypothesis must be pre-registered under `configs/hypotheses/` before training or evaluation begins, with a power/precision justification and zero reuse of consumed test splits:

| Hypothesis ID | Workstream | Primary Endpoint & Threshold | Secondary / Guard Criteria | Failure Meaning & Action |
| :--- | :--- | :--- | :--- | :--- |
| **`P4-H1.1`** | `WS-BIO` (`P4.1A–D`) | On an **untouched external multi-class pathology benchmark**, proposed dual-task/multi-task architecture achieves statistically significant paired $\Delta\text{mPQ} > +0.03$ ($p < 0.05$, slide-level bootstrap) over frozen ResNet34 U-Net baseline **and** `Dead` (or rare-class) `PQ` improves without degrading major-class `PQ` by $> 0.02$ | Classwise ECE $\le 0.05$; zero leakage into PanNuke Fold3; stain-perturbation contact $r \ge 0.80$ | Record architectural negative finding; `PATHOLOGY_PHENOTYPING_VALIDATED` remains locked |
| **`P4-H1.2`** | `WS-BIO` (`P4.1E–G`) | Validated `SlideGraph` descriptors achieve target within-slide sampling precision ($\text{ICC}(2,k) \ge 0.75$ under adaptive tile sampling) and positive ground-truth compartment/spatial agreement | Physical $\mu\text{m}$ units emitted **only** for verified MPP slides (`0` uncalibrated micron violations) | `SPATIAL_REPRESENTATION_VALIDATED` remains locked; keep pixel-space descriptors exploratory |
| **`P4-H2.1`** | `WS-LONG` (`P4.2A–C`) | Generalized longitudinal model (covariate CTMC / Bayesian / CT-HMM / semi-Markov) achieves strictly lower patient-disjoint held-out NLL than frozen `H2.3` CTMC (`< 0.9231`, paired bootstrap $p < 0.05$) while preserving 90% conformal coverage within $\pm 5\%$ (`[0.85, 0.95]`) | `0` unidentifiable transition rate point estimates; zero kinetic overclaiming | Keep `H2.3` homogeneous CTMC as active baseline; record negative result for added complexity |
| **`P4-H2.2`** | `WS-LONG` (`P4.2D–E`) | Reduced 2–3 parameter ODE achieves structural rank $= p$ and finite two-sided 95% profile bounds under realistic clinical surveillance cadence, **and** (`P4.2D`) identifies an admissible external quantitative cohort ($N \ge 30$, $\ge 3$ scans + dosing) | 3-tier `IdentifiabilityReport` mandatory on all fits | If cadence still non-identifiable or no cohort meets criteria, keep `MECHANISTIC_INFERENCE_VALIDATED` as `UNAVAILABLE_MISSING_DATA` |
| **`P4-H3.1`** | `WS-MOL` (`P4.3A–D`) | Multi-assay pathway representations (RNA-seq + mutation + CNV) pass cross-cohort batch-invariance & reproducibility checks and distinguish all 6 molecular missingness states with `0` unprofiled-imputation leaks | Mutation presence strictly separated from inferred pathway activity; every KG edge carries verifiable source + version | `WS-MOL` features remain uncertified for twin integration until QC/missingness contracts pass |
| **`P4-H3.2`** | `WS-VALID` | On a **genuinely untouched external LUAD cohort** ($\ge 60$ evaluation events), shrunk baseline-hazard + slope transport achieves `IBS < KM null`, $|\log(O/E)| \le 0.2231$, and calibration slope 95% CI containing `1.0` | Strictly disjoint $S_{\text{cal}} \cap S_{\text{eval}} = \emptyset$; zero tuning on OncoSG/MSKCC | `SURVIVAL_TRANSPORT_VALIDATED` remains locked; document residual domain shift |
| **`P4-H4.1`** | `WS-TWIN` (`P4.4A–E`) | Sequential Bayesian/modality-aware state updates reduce held-out next-observation NLL vs baseline static state ($p < 0.05$), maintain calibrated uncertainty coverage within $\pm 5\%$, and achieve `0` silent provenance mixing or unsupported non-abstentions | Immutable state version chain; modality-dropout stress test passes without imputation leakage | Twin stays in research-prototype mode; abstain on failing modalities |

---

## 6. Phased Implementation Checklist (`P4.0` – `P4.4`)

### Batch P4.0 — Scientific Reset, Capability Gates & Governance *(Start Here — Blocks P4.1–P4.4)*
- [ ] **`P4-001`**: Freeze Phase 3 baseline (`v3.0-phase3-closeout` verification test), generate machine-readable `artifacts/phase3_capability_matrix.json`, and add `.github/workflows/ci.yml` for observable hosted `pytest` runs.
- [ ] **`P4-002`**: Author formal Phase 4 governance docs (`PHASE4_RESEARCH_CHARTER.md`, `PHASE4_ARCHITECTURE.md`, `PHASE4_DATA_STRATEGY.md`, `PHASE4_VALIDATION_POLICY.md`, `PHASE4_EXIT_CRITERIA.md`) and enforce power/precision fields in `HypothesisSpec` for Phase 4 hypotheses.
- [ ] **`P4-003`**: Implement `CapabilityGateSpec`, `FailureClass`, `configs/capabilities/*.yaml`, `athena_registry.evaluate_capability_gates()`, `require_capability()`, and `GET /api/v1/capabilities` without modifying global `WS5` lockout behavior.
- [ ] **`P4-004`**: Lock consumed Phase 3 test splits (`PANNUKE-FOLD3`, `ONCOSG-LUAD`, `MSKCC-LUAD`) in `athena_registry` so any new Phase 4 hypothesis attempting to use them as primary untouched validation raises `DatasetBoundaryViolationError`; add unit & integration tests under `tests/registry/test_phase4_capabilities.py`.
- **P4.0 Exit Criterion**: All 149+ existing tests plus new capability-gate & consumed-split tests pass in CI; zero Phase 3 statuses or artifacts modified.

### Batch P4.1 (`WS-BIO`) — Biological Representation *(Parallel Track A after P4.0)*
- [ ] **`P4-101`**: Create `packages/athena_biology/` (canonical nuclear ontology map, tissue compartment enum, physical-vs-pixel unit guard).
- [ ] **`P4-102` (`P4.1D`)**: Acquire, license-audit, patient-split, and SHA-256 lock an untouched external multi-class pathology benchmark before model training; register `configs/hypotheses/P4-H1.1.yaml`.
- [ ] **`P4-103` (`P4.1A`)**: Implement HoVer-Net H/V distance-map head, StarDist/Cellpose/boundary-center ablations alongside frozen ResNet34 U-Net in `packages/athena_vision/`.
- [ ] **`P4-104` (`P4.1B` + `P4.1C`)**: Implement incremental multi-task head ablations (compartment + boundary + stain consistency) and rare-class `Dead` nuclei remediation (class-balanced sampling/focal loss, confusion audit, classwise ECE).
- [ ] **`P4-105` (`P4.1F`)**: Implement native SVS/TIFF MPP metadata extractor, level-downsample verification, and unit-tested $\mu\text{m}$ transformation (preserving `PIXEL_SPACE_ONLY` fallback).
- [ ] **`P4-106` (`P4.1E` + `P4.1G`)**: Implement 3-level spatial descriptors, adaptive tile-sampling variance estimator, and typed `SlideGraph` schema (`athena_contracts` + `athena_vision`); validate node/edge biological fidelity prior to GNN experiments.
- [ ] **`P4-107`**: Execute single locked test evaluation of `P4-H1.1` & `P4-H1.2`, persist manifests/cards, and update `PATHOLOGY_PHENOTYPING_VALIDATED` / `SPATIAL_REPRESENTATION_VALIDATED` gates strictly per measured verdict.

### Batch P4.2 (`WS-LONG`) — Longitudinal Patient-State Intelligence *(Parallel Track B after P4.0)*
- [ ] **`P4-201` (`P4.2B`)**: Implement `PatientTimeline` contract in `athena_contracts` and timeline assembler over `NCI_GDC_LONGITUDINAL_FOLLOWUPS` (`athena_longitudinal`).
- [ ] **`P4-202` (`P4.2A` + `P4.2C`)**: Register `P4-H2.1`; implement covariate-conditioned CTMC, Bayesian hierarchical CTMC, CT-HMM, and semi-Markov estimators; benchmark paired patient-disjoint NLL & conformal coverage against frozen `H2.3`.
- [ ] **`P4-203` (`P4.2D`)**: Conduct and publish quantitative longitudinal cohort feasibility & linkage study (TCIA RIDER Lung CT, QIN-LungCT, NSCLC-Radiomics, public RECIST/ctDNA IPD) as `artifacts/p4_longitudinal_cohort_feasibility.json`.
- [ ] **`P4-204` (`P4.2E`)**: Implement reduced 2–3 parameter aggregate growth/response ODE family in `athena_simulation`, run 3-tier structural/practical/posterior identifiability sweeps across observation cadences, and register `P4-H2.2`.
- [ ] **`P4-205`**: Activate `LONGITUDINAL_STATE_FORECAST_VALIDATED` capability under verified contract; update `MECHANISTIC_INFERENCE_VALIDATED` only if both `P4.2D` data and `P4.2E` identifiability criteria pass.

### Batch P4.3 (`WS-MOL`) — Molecular & Pathway Intelligence *(Parallel Track C after P4.0)*
- [ ] **`P4-301` (`P4.3A` + `P4.3D`)**: Implement `MolecularAssayStatus` (6-state missingness) and multi-assay ingestion (RNA-seq expression, somatic mutations, CNV, assay QC, fold-internal batch harmonization) in `athena_data` + `athena_omics`.
- [ ] **`P4-302` (`P4.3B`)**: Implement traceable pathway activity scoring (ssGSEA/GSVA + footprint activity inference) strictly separated from raw somatic mutation indicators.
- [ ] **`P4-303` (`P4.3C`)**: Upgrade `packages/athena_knowledge/` to a typed, versioned, provenance-bearing biological knowledge graph with schema validation and citation/source tests.
- [ ] **`P4-304`**: Run `P4-H3.1` validation tests (missingness isolation, batch invariance, pathway reproducibility) and persist molecular provenance manifests.

### Batch P4.4 (`WS-TWIN`) & `WS-VALID` — Probabilistic Patient-State Twin & Untouched Transport *(Depends on P4.1–P4.3 Validated Contracts)*
- [ ] **`P4-401` (`WS-VALID`)**: Acquire and SHA-256 lock an untouched external LUAD survival cohort ($\ge 60$ events), register `P4-H3.2` (shrunk slope + baseline-hazard adaptation), run single locked test, and update `SURVIVAL_TRANSPORT_VALIDATED`.
- [ ] **`P4-402` (`P4.4A` + `P4.4B`)**: Implement `PatientStateEstimate` and immutable event-driven `StateUpdateEngine` in `packages/athena_twin/` with strict provenance routing and version history.
- [ ] **`P4-403` (`P4.4C` + `P4.4D`)**: Implement modality-aware model selection, OOD/data-sufficiency checks, and explicit abstention paths (`abstained = true`, `estimate = None`).
- [ ] **`P4-404` (`P4.4E`)**: Implement online `ForecastVerificationLedger` tracking forecast-vs-observed residuals, rolling calibration, coverage, and drift alerts; execute `P4-H4.1`.
- [ ] **`P4-405`**: Expose versioned twin state, timeline, and capability-gated endpoints in `apps/api/athena_api/main.py` with visible 6-origin provenance tags; freeze `v4.0-phase4-closeout`.

---

## 7. Downstream Continuity Bridge (Phases 5–8 — Explicitly Out of Scope for Phase 4 Implementation)

Phase 4 establishes the validated biological, longitudinal, molecular, and patient-state substrate required before later phases begin:

- **Phase 5 — Evidence-Grounded Scientific Intelligence & Discovery Engine**: Unified research knowledge graph (`P5-001`), hybrid evidence retrieval (`P5-002`), typed `ScientificClaim` evidence ledger (`P5-003`), competing-mechanism hypothesis generator (`P5.1`), dataset-boundary-aware experiment planner (`P5.2`), bounded multi-agent orchestration (`packages/athena_orchestration/`, `P5.3`), automated falsification engine (`P5.4`), structured research memory (`P5.5`), and three-tier controlled autonomy (`Advisory` / `Supervised` / `Bounded Autonomous`, `P5.6`).
- **Phase 6 — Causal & Simulator-Audited Policy Research**: Supported observational causal estimation beyond refusal (`6.1`), formal simulator validity audit before any new RL run (`6.2`), and non-degenerate policy alternatives (bandits, model-based planning, constrained/robust optimization with abstention, `6.3`).
- **Phase 7 — Unified Research Observatory**: Product workspaces (`Patient Twin`, `Biological Lab`, `Molecular Lab`, `Mechanistic Lab`, `Experiment Studio`, `Research Intelligence`, `Governance`) unlocked strictly in sync with active capability gates and visually distinguishing all six `ProvenanceOrigin` classes.
- **Phase 8 — Independent Scientific Validation & Research Release**: Separate, narrowly scoped reproducible publications (pathology phenotyping/spatial representation, categorical longitudinal response forecasting, mechanistic identifiability/calibration if data permits, multimodal transportability, and evidence-grounded scientific orchestration).
