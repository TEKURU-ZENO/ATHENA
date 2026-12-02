# ATHENA Phase 3 — Master Technical Blueprint
## Biological Intelligence & Mechanistic Validation

- **Document Status**: Pre-Implementation Engineering Specification (No Phase 3 code written yet)
- **Baseline Release**: `v2.4-research-freeze` (`b314520b717f59f4ffba1e0bc4d6f9f1213e7ce4`, pinning code `3e93b5f312dc82b33d69ed7362856127d997e356`)
- **Charter Reference**: [PHASE3_RESEARCH_CHARTER.md](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/docs/PHASE3_RESEARCH_CHARTER.md)
- **Empirical Baseline Reference**: [PHASE2_SCIENTIFIC_CONCLUSIONS.md](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/docs/PHASE2_SCIENTIFIC_CONCLUSIONS.md)
- **Central Research Question**: *Can ATHENA move beyond statistical associations and construct, test, calibrate, and explain mechanistic hypotheses about tumour behaviour using multimodal biological evidence?*

> [!IMPORTANT]
> **Core Engineering Rule**: Phase 3 is not about making ATHENA larger; it is about making its biological conclusions falsifiable and trustworthy. Workstream 5 (Scientific Intelligence Layer) **must not** compensate for weak or non-identifiable evidence in Workstreams 1–4 with sophisticated language or reasoning.

---

## 1. System Architecture & Evidence Provenance

Phase 3 enforces a strictly tiered, unidirectional dependency graph anchored by **Phase 3.0 (Research Infrastructure & Hypothesis Registry)**. Every model output, parameter estimate, biological compartment summary, and counterfactual claim is bound to a five-class evidence taxonomy in `athena_contracts.ProvenanceOrigin`:

| Provenance Class | Meaning | Examples | Phase 3 Rule |
| :--- | :--- | :--- | :--- |
| `OBSERVED_EXTERNAL` | Copied unmodified from verified external records | GDC clinical OS, cBioPortal mutations, longitudinal RECIST/ctDNA scans | Missing values remain `None` (`NaN`); immutable SHA-256 manifest |
| `DERIVED_FROM_OBSERVED` | Deterministically computed from observed data | Compartment-aware WSI features, pathway activity scores | Must declare extractor version & domain-shift sensitivity |
| `PRIOR_HEURISTIC` | Hand-specified biological prior ranges | Uncalibrated ODE priors (`BiophysicalParameters`) | Explicitly flagged as prior assumptions, never fitted evidence |
| `INFERRED_MECHANISTIC` *(New in 3.0)* | Parameters/bounds estimated by fitting mechanistic models to longitudinal observations | Posterior clonal growth rate $r_S$, sensitivity $\alpha$, profile-likelihood bounds | Allowed **only** with empirical fit metrics + identifiability diagnostics |
| `SIMULATED_MECHANISTIC` / `SIMULATOR_TRAINED` | Forward ODE rollouts or policies trained in simulation | Counterfactual adaptive dosing rollouts, OPE policy curves | Cannot be presented as clinical efficacy without causal/support gates |

### Architecture & Workstream Gating Diagram

```mermaid
flowchart TD
    S30["Stage 3.0: Hypothesis Registry, Provenance, Versioning & Data Boundaries"]
    WS1["Stage 3.1 (WS1): Biological Representation<br/>Compartments, Immune/Stromal Phenotypes, Stain Invariance"]
    WS2["Stage 3.2 (WS2): Mechanistic Validation<br/>Longitudinal Inverse Fitting, Identifiability & Conformal UQ"]
    WS3["Stage 3.3 (WS3): Multimodal Representation Learning<br/>Baseline-Hazard Transportability & Complementary Signals"]
    WS4["Stage 3.4 (WS4): Causal & Counterfactual Research<br/>Explicit DAGs, Positivity/Overlap & Sensitivity Bounds"]
    GATE{{"Hard Traceability Gate<br/>WS1–WS4 Exit Criteria Passed?"}}
    WS5["Stage 3.5 (WS5): Scientific Intelligence Layer<br/>Evidence-Grounded Hypothesis Testing & Uncertainty Reporting"]

    S30 --> WS1
    S30 --> WS2
    WS1 --> WS3
    WS2 --> WS3
    WS2 --> WS4
    WS3 --> WS4
    WS1 --> GATE
    WS2 --> GATE
    WS3 --> GATE
    WS4 --> GATE
    GATE -->|"Pass"| WS5
```

---

## 2. Repository Structure & Target Phase 3 Layout

Built on the existing monorepo layout (`packages/`, `apps/`, `scripts/`, `tests/`, `data/`, `artifacts/`, `docs/`) verified at `v2.4-research-freeze`:

```text
ATHENA/
├── packages/
│   ├── athena_contracts/        # Existing DTOs -> Extend with ProvenanceOrigin.INFERRED_MECHANISTIC, HypothesisSpec, ExperimentManifest
│   ├── athena_registry/         # NEW (Stage 3.0): Hypothesis registry, run manifests, parameter/model versioning, gate evaluator
│   ├── athena_core/             # Existing CoxRidge, Uno C, IBS, calibration -> Add baseline-hazard transport & marginal sensitivity bounds
│   ├── athena_data/             # Existing GDC/cBioPortal/MoNuSeg loaders -> Add PanNuke/IHC & longitudinal clinical trajectory ingestors
│   ├── athena_vision/           # Existing Otsu/TinyUNet/Delaunay -> Extend with stain-invariant normalization & compartment/phenotype graphs
│   ├── athena_omics/            # Existing 20-gene/8-pathway GNN -> Extend with continuous transcriptome pathway signatures (ssGSEA/GSVA-like)
│   ├── athena_simulation/       # Existing Lotka-Volterra+PK/PD ODE -> Add longitudinal inverse calibration, FIM/profile-likelihood identifiability
│   ├── athena_twin/             # Existing PatientRecord+prior setup -> Add calibrated posterior twin state vs unidentifiable fallback
│   ├── athena_multimodal/       # Existing cross-attention+Cox -> Add hazard-recalibration transport & external-cohort ablation harnesses
│   ├── athena_causal/           # NEW (Stage 3.4): Causal DAG definitions, propensity/overlap diagnostics, Rosenbaum/marginal sensitivity
│   ├── athena_rl/               # Existing CQL/FQE -> Restrict to sensitivity-bounded causal sim + ESS/support-gated OPE
│   ├── athena_knowledge/        # Existing OncoKB/Reactome graph -> Extend with literature citation & quantitative edge confidence
│   ├── athena_intelligence/     # NEW (Stage 3.5): Evidence-gated hypothesis proposer, simulator orchestrator, falsification reporter
│   └── athena_experiments/      # Existing ablation runner -> Enforce hypothesis registration & automated gate verification per run
├── configs/
│   └── hypotheses/              # NEW (Stage 3.0): YAML/JSON pre-registered falsifiable specifications (H1.1–H5.1)
├── apps/
│   ├── api/athena_api/          # Existing FastAPI service -> Enforce Stage 3.0 provenance & WS1–WS4 gate badges on endpoints
│   └── web/public/              # Existing research UI -> Display hypothesis gate status, identifiability warnings & calibration curves
├── scripts/
│   ├── register_experiment.py   # NEW (Stage 3.0): Validate config + seed + data boundary before running experiments
│   └── ...                      # Existing fetch_*.py & run_experiment.py
└── tests/
    ├── registry/                # NEW (Stage 3.0): Tests blocking unregistered runs, boundary breaches, or un-gated WS5 calls
    ├── integration/             # Existing API gateway tests
    ├── leakage/                 # Existing split & external zero-leakage tests
    └── scientific/              # Existing Cox/ODE/RL tests -> Add inverse calibration, hazard-transport & OPE support tests
```

---

## 3. Module Breakdown Across Existing & New Packages

| Package | Current Maturity (`v2.4`) | Phase 3 Engineering Scope | Target Stage |
| :--- | :--- | :--- | :--- |
| `athena_contracts` | `ProvenanceOrigin` (4 values), `PatientRecord`, `SurvivalModelResult`, `BiophysicalParameters` | Add `INFERRED_MECHANISTIC`, `EvidenceTier`, `HypothesisRegistration`, `IdentifiabilityReport`, `CausalAssumptionsSpec` | 3.0 |
| `athena_registry` *(New)* | None (config scattered in `athena_experiments`) | Pre-registration validator requiring dataset SHA-256, train/val/external boundary hashes, random seeds, metric thresholds, failure criteria | 3.0 |
| `athena_data` | `NCI-GDC` + `cBioPortal` + `MoNuSeg` + `OncoSG` + `MSKCC` | Ingest multi-class pathology ground truth (e.g. PanNuke / CoNSeP / IHC) and public longitudinal lesion/ctDNA cohorts with checksums | 3.0 / 3.1 / 3.2 |
| `athena_vision` | Otsu+Watershed (`PQ=0.4387`), `TinyNucleiUNet` (`PQ=0.4956`), 13 features; fails stain shift (`C=0.48–0.52`) | Macenko/Vahadane & stain-augmented encoders, tissue compartment segmentation (tumour nest/stroma/necrosis), multi-class cell phenotyping, calibrated $\mu\text{m}/\text{px}$ graphs | 3.1 |
| `athena_simulation` | Forward LV+2-comp PK/PD ODE (`PRIOR_HEURISTIC`), local sensitivity Jacobian | Nonlinear least squares / Bayesian (MCMC / variational) longitudinal trajectory fitting, profile likelihoods, Fisher Information identifiability filter, split-conformal residual bands | 3.2 |
| `athena_twin` | Assembles `PatientRecord` + heuristic prior center | Separates observed longitudinal twins (`INFERRED_MECHANISTIC` posterior parameters) from cross-sectional patients (explicitly non-identifiable) | 3.2 |
| `athena_core` & `athena_multimodal` | `CoxRidge`, Uno C, IBS, landmark calibration, cross-attention fusion | External baseline-hazard $S_0(t)$ transport & density-ratio adaptation; continuous RNA/CNV pathway alignment vs clinical-only null baselines | 3.3 |
| `athena_omics` | Binary 20-gene + 8-pathway projection | Extend optional encoder inputs to bulk transcriptome pathway scores & CNA/TMB signatures with explicit `omics_profiled` modality masks | 3.3 |
| `athena_causal` *(New)* & `athena_rl` | Simulator CQL/FQE (`0.855` cross-seed disagreement) | Explicit SCM/DAG specifications, overlap/positivity audit, marginal sensitivity parameter $\Gamma$, doubly-robust/ESS-gated OPE, Q-margin / ensemble stabilization | 3.4 |
| `athena_knowledge` & `athena_intelligence` *(New)* | Static 10-gene OncoKB/Reactome dict | Evidence-indexed query engine orchestrating WS1–WS4 ablations, testing competing mechanistic hypotheses, strictly blocked unless WS1–WS4 exit gates pass | 3.5 |

---

## 4. Formal Hypotheses (`H1.1–H5.1`), Protocols & Acceptance Criteria

All comparisons below use the frozen `v2.4-research-freeze` baselines as reference anchors (`L0_stage_only` C = `0.6696`, `L0_all_nll` C = `0.6846` / IBS `0.1796`, `L3_clin_only_meta` C = `0.6878` / IBS `0.1822`, OncoSG `clinical_nll_penalty` C = `0.7120` / IBS `0.1835`, MSKCC `clinical_nll_penalty` C = `0.7600` / IBS `0.0717`).

| ID | Workstream | Falsifiable Hypothesis | Experimental Protocol | Quantitative Acceptance Criteria | Failure / Null Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1.1** | WS1 | Stain-invariant normalization and stain-augmented features stabilize histopathology survival transfer across H&E intensity batches. | Train survival model on light/dark hematoxylin TCGA subsets split at median intensity (`0.1012` in v2.4) and test cross-batch without target labels. | Cross-stain holdout C-index $\ge 0.60$ **or** paired $\Delta C \ge +0.05$ ($p < 0.05$) over v2.4 raw baseline (`0.4789–0.5174`); TSS staining variance contribution $< 10\%$ of feature variance. | Reject if cross-stain C stays indistinguishable from `0.50` or gain disappears after adjusting for clinical Stage. |
| **H1.2** | WS1 | Multi-class cell phenotyping + tumour/stroma/immune compartment graphs reflect biological architecture reproducibly across tiles. | Validate multi-class nuclear segmentation on held-out public multi-class pathology datasets; run 3-tile vs 6-tile and stain-shift stability checks on TCGA-LUAD. | Phenotype-level F1 / PQ $\ge 0.55$ on multi-class test split; spatial immune-tumour contact metrics retain cross-tile Pearson $r \ge 0.85$ and cross-stain $r \ge 0.80$. | Reject if cell phenotypes collapse to size/intensity artifacts or drop below `r = 0.80` under stain perturbation. |
| **H2.1** | WS2 | Calibrating the Lotka-Volterra + PK/PD ODE against real longitudinal tumour-burden scans outperforms persistence/linear baselines out-of-sample. | Temporal split or leave-patient-out CV on longitudinal tumour burden + dosing trajectories; wrap residuals in split-conformal bands. | Held-out post-horizon trajectory RMSE strictly lower than last-observation-carried-forward & log-linear baselines ($p < 0.05$ paired); conformal empirical coverage within $\pm 5\%$ of nominal $(1-\alpha)$. | Reject if ODE fit overfits training timepoints without improving held-out forecast error or miscalibrates coverage. |
| **H2.2** | WS2 | Profile likelihood & Fisher Information identify which mechanistic parameters are constrained by sparse clinical imaging vs structurally non-identifiable. | Compute profile likelihood & Jacobian condition numbers per longitudinal patient and cohort prior sensitivity. | Composite observable parameters (e.g., net growth $r_{\text{net}}$, effective drug kill) show bounded 95% profile intervals; unidentifiable ratios (e.g. $R_0$ vs $r_R$ in non-resistant scans) automatically marked unidentifiable. | Fail gate if point estimates are emitted for non-identifiable parameters without marginalizing priors. |
| **H3.1** | WS3 | Baseline-hazard transport & prevalence recalibration resolve external IBS inflation without losing discrimination. | Fit survival weights on TCGA+CPTAC (`N=507`); evaluate on OncoSG (`n=302`) and MSKCC (`n=604`) under pre-specified hazard adaptation protocols. | External IBS strictly below each external cohort's KM null IBS (`0.1860` OncoSG; `0.0474` MSKCC); landmark `calibration_slope` $\in [0.80, 1.25]$ and `observed_expected_event_ratio` $\in [0.85, 1.15]$ at `365d` and `730d`. | Reject if external IBS exceeds KM null or requires per-patient test-set label peeking. |
| **H3.2** | WS3 | Continuous pathway/transcriptomic & WS1 biological pathology features provide complementary signal over clinical covariates. | Nested OOF CV (`N=507` / `N=141`) + zero-shot OncoSG/MSKCC transfer compared strictly against `L0_all_nll` and `L3_clin_only_meta`. | Paired bootstrap $\Delta C > 0$ ($p < 0.05$) on **both** internal OOF CV and $\ge 1$ external cohort, with non-inferior IBS ($\Delta\text{IBS} \le 0$). | Explicitly publish negative finding if clinical-only meta-Cox remains unbeaten (never tune post hoc on external splits). |
| **H4.1** | WS4 | Treatment-response counterfactuals remain bounded under explicit unmeasured-confounding sensitivity analysis. | Specify causal DAG + propensity/overlap checks over treatment/biomarker subgroups; compute marginal sensitivity bounds as $\Gamma$ varies. | Positivity overlap thresholds enforced before counterfactual estimation; automated sensitivity curve identifies exact $\Gamma^*$ where policy ranking reverses. | Block counterfactual recommendation whenever support overlap fails or $\Gamma^* \approx 1.0$. |
| **H4.2** | WS4 | Support-aware policy regularization + continuous/Q-margin stabilization reduce offline RL cross-seed instability and FQE bias. | Train finite-horizon offline policies across 5+ seeds (`42..46`+); audit via doubly-robust / ESS-bounded OPE stratification. | Cross-seed exact/tolerant action disagreement $< 0.25$ on high-support states (down from `0.855`); high-support OPE MAE significantly improved and low-ESS states abstained. | Fail gate if policy still flips actions arbitrarily across seeds or claims gains in zero-support trajectory tail (`ESS` below threshold). |
| **H5.1** | WS5 | *(Gated on WS1–WS4)* Automated scientific intelligence proposes, simulates, and falsifies traceable mechanistic hypotheses cleanly. | Inject benchmark scientific discrepancies (e.g., MSKCC shift, Stage III–IV residual) and audit claim provenance via CI + blinded expert review. | 100% automated schema trace to registered hypothesis ID, dataset SHA-256, and statistical test output; 0 unsupported causal/clinical claims. | Automatically disable WS5 output path if any WS1–WS4 gate fails or any ungrounded claim appears. |

---

## 5. Dependencies & Boundaries

### Internal Stage Dependency Order
`Stage 3.0 (Registry & Boundaries)` $\rightarrow$ `[Stage 3.1 (WS1) || Stage 3.2 (WS2)]` $\rightarrow$ `Stage 3.3 (WS3)` $\rightarrow$ `Stage 3.4 (WS4)` $\rightarrow$ `Stage 3.5 (WS5, gated)`

- **WS5 Hard Lockout**: `athena_intelligence` API routes and CLI commands must check `registry.verify_all_prerequisite_gates(["WS1", "WS2", "WS3", "WS4"])` at runtime and refuse synthesis/explanation generation if any upstream gate is `FAILED` or `PENDING`.
- **Data Boundary Invariants**:
  - **Calibration / Selection Set**: Cross-validation folds inside `TCGA-LUAD` (`n=301`) and `CPTAC-LUAD` (`n=207`).
  - **Frozen External Benchmarks**: `OncoSG-LUAD` (`n=302`) and `MSKCC-LUAD` (`n=604`) remain strictly locked holdouts untouched by hyperparameter search, feature selection, or threshold tuning.
  - **Pathology Benchmark Isolation**: `MoNuSeg 2018` train/test splits remain strictly separated; any newly added multi-class nucleus dataset must define its own disjoint patient/slide split hash before feature extraction.

### Minimal Package Dependencies Beyond `v2.4`
Existing stack in [environment_freeze.txt](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/artifacts/environment_freeze.txt) (`numpy 2.4.2`, `scipy 1.17.1`, `scikit-learn 1.8.0`, `scikit-image 0.26.0`, `torch 2.14.1+cu130`, `pandas`, `pydantic`, `fastapi`, `pytest`) covers Stages 3.0–3.5 with minimal additions:
- **Required**: `pyyaml` (already in [pyproject.toml](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/pyproject.toml)) for declarative `configs/hypotheses/*.yaml` registration.
- **Optional (WS1 / WS2)**: Standard `scipy.optimize` / `torch` already installed; if Bayesian MCMC (`emcee` or `numpyro`) or standardized slide stain tools are evaluated in WS1/WS2, they must be added via explicit Stage-specific dependency PRs after protocol registration.

---

## 6. Phased Implementation Checklist

### Stage 3.0 — Research Infrastructure & Hypothesis Registration *(Start Here)*
- [ ] **P3-001**: Extend `athena_contracts.ProvenanceOrigin` with `INFERRED_MECHANISTIC` and add typed schemas (`HypothesisSpec`, `MetricThreshold`, `DatasetBoundarySpec`, `RunManifest`).
- [ ] **P3-002**: Implement `packages/athena_registry` enforcing pre-registered YAML configs (`configs/hypotheses/H1.1..H5.1.yaml`), manifest SHA-256 verification, git commit logging, deterministic seed pinning, and automated pass/fail verdict generation.
- [ ] **P3-003**: Update `athena_experiments` and `scripts/run_experiment.py` so no Phase 3 benchmark executes without a valid registered hypothesis ID and locked external cohort boundary check.
- [ ] **P3-004**: Add `tests/registry/` verifying: (a) unregistered experiments fail fast, (b) external cohort leakage triggers boundary violation errors, (c) WS5 execution is blocked while WS1–WS4 gates are unmet.
- **Stage 3.0 Exit Gate**: `pytest` passes registry + boundary enforcement tests; dummy/baseline run emits versioned run manifest with exact provenance tags.

### Stage 3.1 — Biological Histopathology Representation (WS1)
- [ ] **P3-101**: Ingest a verified public multi-class nuclear/tissue-compartment benchmark into `data/raw/` with SHA-256 manifest in `raw_data_manifest.json`.
- [ ] **P3-102**: Implement stain-invariant normalization / augmentation pipeline and tissue compartment + multi-class phenotype extractors in `athena_vision`, preserving `NaN` on missing/blank tiles.
- [ ] **P3-103**: Run pre-registered **H1.1** (cross-stain TCGA transfer) and **H1.2** (multi-class phenotype validation + 3-vs-6 tile stability) protocols.
- **Stage 3.1 Exit Gate**: H1.1 & H1.2 outcomes recorded (pass or documented negative result); stain-shift sensitivity bounded and logged.

### Stage 3.2 — Mechanistic Validation & Identifiability (WS2)
- [ ] **P3-201**: Ingest verified public longitudinal clinical oncology tumour-burden trajectories (with treatment cycles and timestamps) into `athena_data` with strict patient-level splits.
- [ ] **P3-202**: Implement nonlinear/Bayesian trajectory calibration, profile-likelihood / FIM identifiability diagnostics, and split-conformal residual bands in `athena_simulation` and `athena_twin`.
- [ ] **P3-203**: Execute pre-registered **H2.1** and **H2.2** protocols; verify empirical conformal coverage and automatic rejection of unidentifiable point estimates.
- **Stage 3.2 Exit Gate**: Clear table partitioning identifiable vs non-identifiable parameters; out-of-sample forecast benchmark published.

### Stage 3.3 — Multimodal Representation & Transportability (WS3)
- [ ] **P3-301**: Implement external baseline-hazard $S_0(t)$ transport & recalibration evaluators in `athena_core` and execute **H3.1** on `OncoSG-LUAD` and `MSKCC-LUAD`.
- [ ] **P3-302**: Test continuous pathway/transcriptome signatures (`athena_omics`) + WS1 biological features (`athena_multimodal`) under **H3.2** against `L0_all_nll` and `L3_clin_only_meta`.
- **Stage 3.3 Exit Gate**: Calibrated external IBS < KM null demonstrated under H3.1; H3.2 either establishes external $\Delta C$ gain or records an explicit audited negative result.

### Stage 3.4 — Causal & Counterfactual Research (WS4)
- [ ] **P3-401**: Implement `packages/athena_causal` with formal DAG contracts, positivity/overlap diagnostics, and marginal sensitivity ($\Gamma$) bounds (**H4.1**).
- [ ] **P3-402**: Harden finite-horizon offline RL + support/ESS-gated OPE in `athena_rl` (**H4.2**) to measure and reduce cross-seed disagreement.
- **Stage 3.4 Exit Gate**: Every counterfactual output reports explicit overlap status and sensitivity tipping point $\Gamma^*$; OPE abstains cleanly in unsupported regions.

### Stage 3.5 — Scientific Intelligence Layer (WS5 — *Gated on Stages 3.1–3.4*)
- [ ] **P3-501**: Build `packages/athena_intelligence` orchestrating evidence-linked hypothesis queries, simulation execution, and competing-explanation scoring strictly over validated WS1–WS4 outputs.
- [ ] **P3-502**: Wire provenance-verified UI badges and falsification logs into `apps/api/athena_api` and `apps/web/public`; run **H5.1** CI schema trace and blinded evidence audits.
- **Stage 3.5 Exit Gate**: 100% automated provenance verification across generated reports and zero ungrounded biological or clinical claims.
