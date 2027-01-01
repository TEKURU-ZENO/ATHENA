# ATHENA Controlled-Access Clinical Trial Data Protocol (`MECHANISTIC_INFERENCE_VALIDATED`)

- **Capability Gate**: `MECHANISTIC_INFERENCE_VALIDATED`
- **Current Status**: **`UNAVAILABLE_MISSING_DATA`** (`FailureClass.DATA_UNAVAILABILITY`)
- **Blocking Hypotheses**: `H2.1` (Phase 3), `P4-H2.2` (Phase 4)
- **Hard Governance Rule**: Synthetic trajectories, simulated ODE rollouts, or categorical clinical follow-up labels (`CR`/`PR`/`SD`/`PD`) MUST NEVER substitute for empirical longitudinal tumour-burden calibration.

---

## 1. Completed Public-Data Audits Confirming Unavailability
1. **NCI GDC LUAD Longitudinal Follow-ups** (`NCI_GDC_LONGITUDINAL_FOLLOWUPS`, 689 cases): Contains dated categorical disease-response observations (used for active `H2.3` CTMC forecasting) but **zero** serial quantitative RECIST sum-of-longest-diameters (SLD) measurements linked to systemic drug dosing schedules.
2. **TCIA NBIA Lung Imaging Audit** (`artifacts/p4_longitudinal_cohort_feasibility.json`, 6 public lung collections including `ACRIN-NSCLC-FDG-PET` with 165 multi-visit patients): **0 / 6** public collections link structured RECIST lesion diameters with dated systemic drug dosing schedules.

## 2. Minimum Empirical Dataset Specification Required to Unblock `H2.1`
To legitimately reopen `H2.1` and test empirical calibration of `INFERRED_MECHANISTIC` ODE parameters:
- **Cohort Size**: $\ge 30$ independent LUAD / NSCLC patients with $\ge 3$ dated quantitative lesion-burden measurements per patient ($\ge 4$ timepoints across $\ge 2$ dosing regimes to break quarterly dosing aliasing identified in `P4-H2.2`).
- **Required Fields**:
  1. De-identified `patient_id` (verified zero overlap with TCGA-LUAD, CPTAC-LUAD, OncoSG, MSKCC-2020, and MSKCC-2023).
  2. Serial quantitative tumour burden (`RECIST_SLD_mm` or volumetric `cm^3`) with exact measurement timestamp (`days_from_baseline`) and modality (`CT` / `PET-CT`).
  3. Systemic therapy administration log (`drug_name`, `dose_mg_or_intensity`, `start_day`, `stop_day`, `cycle_number`).
  4. Measurement uncertainty / inter-reader variance estimate (for likelihood weighting).
  5. Patient-level train / held-out longitudinal split locked prior to parameter fitting.

## 3. Target Controlled-Access Repositories (DUA Required)
1. **Project Data Sphere** (Phase III NSCLC control-arm clinical trial IPD with RECIST + cycle-level chemotherapy/TKI dosing).
2. **Vivli / YODA Project** (controlled-access oncology trial IPD with longitudinal target-lesion tables).
3. **AACR Project GENIE BPC NSCLC** (controlled-access longitudinal PRISSMM imaging progression + systemic therapy timelines).

## 4. Pre-Registered Acceptance Criteria Upon Data Acquisition
- Out-of-sample longitudinal tumour-burden prediction MAE/RMSE strictly beats persistence and linear-extrapolation baselines on patient-disjoint held-out trajectories (paired bootstrap $p < 0.05$).
- All three `IdentifiabilityReport` tiers (`StructuralIdentifiability`, `PracticalIdentifiability`, `PosteriorUncertainty`) reported; non-identifiable parameters strictly prohibited from point-estimate biological claims.
- All raw files hashed into `data/manifests/raw_data_manifest.json` with license & DUA provenance recorded before execution.
