# ATHENA Phase 7 Research Charter (`P7-001`)
## Multiscale Biological Intelligence & Patient-State Integration

- **Programme Status**: Planned (`P7.0` ready to start following `v6.0-phase6-complete`)
- **Baseline Anchor**: `v6.0-phase6-complete` (preserving `v2.4`, `v3.0`, `v4.0`, `v5.0`, `v5.1`, `v6.0` verdicts & capability locks untouched)
- **Mission**: *Connect ATHENA's validated clinical, molecular, and categorical longitudinal layers into a coherent, ontology-governed, uncertainty-aware multiscale patient-state representation $p(z_t, \theta \mid E_{1:t}, M)$ — while explicitly gating unvalidated pathology/spatial and mechanistic layers so partial modality availability never silently promotes unsupported features.*

> [!IMPORTANT]
> **Five Core Scientific Invariants for Phase 7**
> 1. **Capability-Gated Modality Inclusion**: Pathology (`PATHOLOGY_PHENOTYPING_VALIDATED`) and spatial (`SPATIAL_REPRESENTATION_VALIDATED`) encoders are architecturally supported as plug-in modules, but remain **hard-disabled at runtime** for confirmatory inference while their capability gates are locked.
> 2. **Strict Mechanistic Honesty**: The latent posterior $p(z_t, \theta \mid E_{1:t}, M)$ represents empirical clinical/molecular/categorical-response state uncertainty — NEVER a claimed individualized mechanistic tumour-kinetics digital twin while `MECHANISTIC_INFERENCE_VALIDATED = UNAVAILABLE_MISSING_DATA`.
> 3. **RNA Proxy vs Protein Activity Separation**: Expression-derived pathway scores (including signed two-tailed `PI3K_AKT_mTOR` ssGSEA) remain explicitly tagged `DERIVED_FROM_OBSERVED` RNA proxies, strictly distinct from protein phosphorylation, signalling flux, or somatic mutation status.
> 4. **Zero Silent Missing-Modality Imputation**: Missing assays/modalities stay explicitly structured (`ModalityMask` / 6-state `MolecularAssayStatus`); fusion architectures operate over observed subsets $M$ with calibrated uncertainty inflation.
> 5. **Global WS5 & Clinical Decision Boundaries Unchanged**: `SCIENTIFIC_AUTONOMY_ENABLED` remains `LOCKED_GLOBAL_WS5` (`HTTP 423`), and clinical treatment/dosing recommendations remain permanently prohibited.

---

## 1. Central Research Questions
1. **Ontology & Coordinate Semantics (`P7.0`)**: Can a versioned biological ontology unify gene, protein, mutation, pathway, cell phenotype, tissue compartment, patient/sample hierarchy, temporal day-space, and pixel-vs-micron spatial coordinates with deterministic provenance & uncertainty propagation?
2. **Missing-Modality-Aware Multimodal Fusion (`P7.1`)**: Across harmonized LUAD cohorts (`TCGA-LUAD`, `CPTAC-LUAD`) and independent external cohorts, how do early fusion, late fusion, and gated mixture-of-experts compare under realistic modality dropout, OOD shifts, and strict incremental ablation against clinical-only baselines?
3. **Probabilistic Patient-State Evolution (`P7.2`)**: Extending `StateUpdateEngine` (`P4-H4.1`) with explicit observed-vs-latent decomposition, modality-specific observation likelihoods, stale-evidence abstention, and online calibration/drift monitoring — does multiscale state evolution preserve conformal coverage and improve sequential log-likelihood without leaking unvalidated modalities?
4. **Biological Interaction & Pathway-Microenvironment Modelling (`P7.3`)**: Can directional, context-aware pathway-gene-TME interaction networks validate biological consistency against independent molecular evidence while explicitly distinguishing curated priors, RNA proxies, and observed cohort associations?
5. **Multiscale Validation & Scoped Model Cards (`P7.4`)**: Do cell-, tissue-, sample-, and patient-level validation benchmarks quantify cross-modal consistency, uncertainty propagation, dropout robustness, and temporal stability with zero overclaiming?
