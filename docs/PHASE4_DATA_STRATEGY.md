# ATHENA Phase 4 — Data Strategy & Consumed-Split Governance

- **Master Specification**: [`PHASE4_MASTER_BLUEPRINT.md`](PHASE4_MASTER_BLUEPRINT.md)
- **Root Manifest**: [`raw_data_manifest.json`](../data/manifests/raw_data_manifest.json)

---

## 1. Consumed-Split Lock Policy (`P4-004`)

Test splits already inspected during Phase 2.4 or Phase 3 are **permanently retired as untouched evaluation benchmarks**. In `athena_registry.verify_dataset_boundaries()`, any Phase 4+ hypothesis (`programme_phase >= 4` or `P4-*`) referencing a consumed dataset with `role != HISTORICAL_FROZEN_REFERENCE` or `allow_hyperparam_tuning == true` fails immediately with `DatasetBoundaryViolationError`:

| Dataset ID | Manifest SHA-256 | Prior Reads | Permitted Phase 4 Role |
| :--- | :--- | :--- | :--- |
| `PANNUKE-FOLD3` | `5684f09517e81ff18e570608a54741e4e6715a93cbe08e32dbec3d60513457a0` | `H1.2`, `H1.3` | `HISTORICAL_FROZEN_REFERENCE` only (no tuning, no primary acceptance) |
| `ONCOSG-LUAD` | `d99218ada87ff7b8e164133b8883ef6acf1e2241912f82d07753dbff27f7ea9c` | Phase 2.4, `H3.1`, `H3.3` | `HISTORICAL_FROZEN_REFERENCE` only |
| `MSKCC-LUAD` | `5454afdfb2ada8720e67877744759a825ac92d64c2c4ffcce7a69f12fb9d24b5` | Phase 2.4, `H3.1`, `H3.3` | `HISTORICAL_FROZEN_REFERENCE` only |

Internal cohorts (`TCGA-LUAD`, `CPTAC-LUAD`, `TCGA-LUAD-WSI-DENSE`, `GDC-LONGITUDINAL-FOLLOWUPS`) remain `CALIBRATION_CV` development pools only and are never reported as untouched external holdouts.

## 2. Acquisition Requirements for New Phase 4 Datasets

Every new dataset admitted in Phase 4 must pass a pre-training manifest lock recording: source URL/DOI, license/DUA status, patient/slide disjointness from all existing ATHENA cohorts, SHA-256 digest, and explicit role (`BENCHMARK_TRAIN`, `UNTOUCHED_EXTERNAL_HOLDOUT`, or `DISJOINT_TARGET_ADAPTATION`):

1. **Pathology (`P4.1D`)**: Independent multi-class nuclear benchmark (e.g., CoNIC/Lizard or NuCLS) with harmonized ontology mapping in `athena_biology`.
2. **Physical Scale (`P4.1F`)**: Native GDC SVS TIFF MPP headers; until verified, `PIXEL_SPACE_ONLY` remains enforced.
3. **Longitudinal Quantitative Burden (`P4.2D`)**: Feasibility & linkage audit of TCIA RIDER Lung CT / QIN-LungCT / NSCLC-Radiomics / clinical-trial IPD RECIST or ctDNA ($N \ge 30$, $\ge 3$ dated scans, dosing dates, uncertainty bounds).
4. **Molecular Multi-Assay (`P4.3A`)**: RNA-seq expression + CNV + somatic mutation panels with explicit 6-state missingness (`MolecularAssayStatus`).
5. **External Clinical Transport (`WS-VALID`)**: Untouched public LUAD survival cohort with $\ge 60$ evaluation events to ensure calibration-slope statistical power.
