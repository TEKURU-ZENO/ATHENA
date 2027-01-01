# ATHENA Phase 7 — Master Technical Blueprint
## Multiscale Biological Intelligence & Patient-State Integration (`P7.0`–`P7.4`)

- **Document Status**: Pre-Implementation Engineering Specification (`v7.0-plan`)
- **Prerequisite Baseline**: `v6.0-phase6-complete`
- **Target Representation**:
  $$p(z_t, \theta \mid E_{1:t}, M)$$
  where $z_t$ is the multiscale patient state at day $t$, $\theta$ are explicit versioned model parameters, $E_{1:t}$ is the cryptographically ordered evidence timeline, and $M \subseteq \{\text{clinical}, \text{molecular}, \text{longitudinal}, \text{pathology}_{\text{gated}}\}$ is the exact observed modality mask.

---

## 1. Repository Architecture Evolution

```text
packages/
├── athena_contracts/
│   └── + BiologicalEntity, OntologyMapping, CoordinateFrame, ModalityMask,
│         MultiscaleLatentState, FusionComparisonReport, MultiscaleModelCard
├── athena_ontology/                 # NEW (P7.0): Versioned biological ontology & coordinate governance
│   ├── __init__.py
│   ├── entities.py                  # Gene/Protein/Mutation/Pathway/CellPhenotype/Compartment canonical IDs
│   ├── hierarchy.py                 # Patient -> Sample -> Slide/Assay -> Measurement provenance graph
│   ├── coordinates.py               # Temporal (days from t0) + Spatial (PIXEL_SPACE_ONLY vs MICRON_CALIBRATED)
│   └── uncertainty.py               # Analytical & Monte Carlo uncertainty + 6-origin provenance propagation
├── athena_multimodal/               # EXTENDED (P7.1): Missing-modality-aware fusion & OOD detection
│   ├── encoders.py                  # Clinical, Molecular (6-state aware), Longitudinal, & Gate-Locked Pathology encoders
│   ├── fusion.py                    # Early fusion, Late fusion, Uncertainty-Weighted Gated Mixture-of-Experts
│   ├── consistency.py               # Cross-modal consistency & Mahalanobis/energy OOD detectors
│   └── ablations.py                 # Modality-dropout & incremental-contribution paired bootstrap suite
├── athena_twin/                     # EXTENDED (P7.2): Formal probabilistic state evolution p(z_t, theta | E_1:t, M)
│   ├── latent_state.py              # Explicit ObservedState vs LatentState separation + posterior intervals
│   ├── observation_models.py        # Modality-specific likelihoods (Clinical, Molecular, Longitudinal CTMC)
│   └── drift_monitor.py             # Online calibration slope, conformal coverage & stale-evidence abstention
├── athena_knowledge/                # EXTENDED (P7.3): Directional pathway-gene-TME network modelling
│   └── pathway_network.py           # Regulatory sign propagation, RNA-proxy vs protein-activity guard, TME links
└── athena_experiments/
    └── p7_multiscale_validation.py  # P7.4: Cell/tissue/sample/patient validation & scoped model cards

configs/
├── ontology/biological_ontology_v1.yaml
├── hypotheses/P7-H1.1.yaml .. P7-H4.1.yaml
└── capabilities/MULTISCALE_PATIENT_STATE_VALIDATED.yaml
```

---

## 2. Stage-by-Stage Implementation Plan & Exit Criteria (`P7.0`–`P7.4`)

### Stage `P7.0` — Biological Ontology & Shared Contracts (`P7-001`–`P7-012`)
- **Tasks**:
  - `P7-001`–`P7-004`: Define canonical versioned biological ontology (`HGNC` genes, `UniProt` proteins, `Reactome`/canonical pathways, cell phenotypes, tissue compartments) with strict synonym resolution and mapping validator.
  - `P7-005`–`P7-007`: Formalize `Patient -> Sample -> Assay/Slide -> Measurement` entity relationships and temporal (`days_since_t0`) + spatial (`PIXEL_SPACE_ONLY` enforced when MPP absent) coordinate frames.
  - `P7-008`–`P7-010`: Implement deterministic uncertainty & 6-origin provenance propagation algebra (preserving conservative origin precedence — never upgrading `DERIVED_FROM_OBSERVED` or `SIMULATED_MECHANISTIC` to `OBSERVED_EXTERNAL`).
  - `P7-011`–`P7-012`: Version ontology snapshots (`configs/ontology/biological_ontology_v1.yaml`) with SHA-256 verification and unit tests rejecting unmapped identifiers or invalid coordinate conversions.
- **Exit Gate**: 100% of entities across `athena_omics`, `athena_knowledge`, `athena_biology`, and `athena_twin` validate cleanly against the versioned ontology.

### Stage `P7.1` — Missing-Modality-Aware Multimodal Representation (`P7-101`–`P7-116`)
- **Tasks**:
  - `P7-101`–`P7-105`: Implement modality-specific encoders for Clinical, Multi-Assay Molecular (6-state missingness-aware, signed two-tailed pathway proxies), Categorical Longitudinal (`H2.3`), and Gate-Locked Pathology (refuses confirmatory activation unless `PATHOLOGY_PHENOTYPING_VALIDATED = ACTIVE`).
  - `P7-106`–`P7-110`: Implement and benchmark **Early Fusion**, **Late Fusion**, and **Uncertainty-Aware Gated Mixture-of-Experts (MoE)** over arbitrary observed modality masks $M$ with zero silent imputation.
  - `P7-111`–`P7-114`: Implement cross-modal consistency checks (e.g., somatic driver mutation vs downstream transcriptional signature agreement) and Mahalanobis/likelihood-based OOD detection flagging distribution shifts.
  - `P7-115`–`P7-116`: Run pre-registered patient-disjoint CV incremental modality ablations (`Clinical`, `Clinical+Molecular`, `Clinical+Longitudinal`, `Clinical+Molecular+Longitudinal`) with paired bootstrap 95% CIs on C-index, Uno's C, IBS, and calibration slope — preserving negative results if molecular fusion still adds no survival discrimination!
- **Exit Gate**: Modality-dropout tests confirm zero silent imputation leaks, monotonic uncertainty widening as modalities drop out, and verified capability-gate blocking of locked pathology features.

### Stage `P7.2` — Probabilistic Patient-State Evolution (`P7-201`–`P7-214`)
- **Tasks**:
  - `P7-201`–`P7-205`: Extend `StateUpdateEngine` with explicit `ObservedState` vs `LatentState` separation, posterior uncertainty intervals over $z_t$ and model parameters $\theta$, and modality-specific observation likelihood updates.
  - `P7-206`–`P7-210`: Add temporal transition updates (active `H2.3` categorical CTMC), immutable evidence-version & model-version tracking, stale-evidence abstention (`evidence_freshness_days > max_staleness_days`), and missing-modality graceful degradation.
  - `P7-211`–`P7-214`: Build online `DriftMonitor` tracking rolling conformal coverage, NLL drift, and calibration-in-the-large alerts across sequential patient forecasts.
- **Exit Gate**: Sequential forecast verification preserves/improves upon `P4-H4.1` (`delta_NLL < 0`, $p < 0.05$, 90% conformal coverage within $\pm 5\%$), triggers abstention cleanly on stale or OOD inputs, and keeps `mechanistic_latent_state = None` while `MECHANISTIC_INFERENCE_VALIDATED` is unavailable.

### Stage `P7.3` — Biological Interaction & Pathway-Microenvironment Modelling (`P7-301`–`P7-310`)
- **Tasks**:
  - `P7-301`–`P7-305`: Build directional regulatory network representation over `athena_knowledge` encoding activating/inhibiting edges, explicit RNA-expression-proxy vs protein-activity distinction, and pathway-pathway crosstalk.
  - `P7-306`–`P7-310`: Model exploratory tumour-microenvironment (immune/stromal/necrotic) hypotheses linked strictly to curated evidence & observed molecular immune signatures (`CD8A`, `IFNG`, `CXCL9`, `CD274`), validating biological consistency against held-out TCGA/CPTAC expression contrasts without claiming validated WSI TME graphs.
- **Exit Gate**: Directional network predictions match independent observed mutation-pathway contrasts (e.g., `KEAP1 -> NRF2`, `STK11 -> PI3K/mTOR signed proxy`, `TP53 -> DNA repair`) while tagging every edge with provenance and epistemic status.

### Stage `P7.4` — Multiscale Research Validation & Scoped Model Cards (`P7-401`–`P7-410`)
- **Tasks**:
  - `P7-401`–`P7-405`: Execute hierarchical validation across cell/tissue (historical diagnostic scope only while pathology locked), sample (molecular harmonization + directional pathway consistency), and patient (multimodal survival + sequential state forecasting) levels.
  - `P7-406`–`P7-410`: Test uncertainty propagation, modality-dropout degradation, patient-level temporal stability, and cross-cohort transfer (`TCGA <-> CPTAC`, zero reuse of consumed external holdouts); emit machine-readable `MultiscaleModelCard` JSON + markdown cards with explicit locked-capability disclosures.
- **Exit Gate**: End-to-end multiscale validation passes with zero silent promotion of locked pathology/mechanistic/policy features, zero consumed-split reuse, and full API/UI provenance visibility.

---

## 3. Handoff to Phases 8 & 9
- **Phase 8 (Independent Validation, Unified Research Observatory & Scientific Release)**: Consumes Phase 7's ontology, multiscale patient-state API, and model cards to deliver the 6 integrated Observatory workspaces and independently validated scientific release packages.
- **Phase 9 (Conditional Scientific Autonomy)**: Re-evaluates global `WS5` only if all Phase 3/4/6/7 scientific and security gates pass independently.
