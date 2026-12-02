# ATHENA — Phase 2 Audited Research Platform

**ATHENA** (*Adaptive Therapeutic & Health Intelligence through Evidence, Neurobiology and Autonomous Reasoning*) is a computational oncology research platform built on strictly audited **real external LUAD cohorts** paired with an explicitly labeled **mechanistic simulator & simulator-trained RL sandbox**.

> **Important Scientific Scope (Phase 2 Remediation)**
> - **Observed External Clinical & Survival Outcomes (`OBSERVED_EXTERNAL`)**: Strictly restricted to lung **adenocarcinoma** (`TCGA-LUAD`, `n = 301`; `CPTAC-LUAD`, `n = 207`) from NCI GDC and cBioPortal (`luad_tcga_pan_can_atlas_2018`, `luad_cptac_gdc`, `luad_cptac_2020`). Missing values remain `null`/`NaN` with explicit missingness indicators; imputation/scaling are fitted strictly inside each CV training fold.
> - **Derived Real Histopathology Spatial Graphs (`DERIVED_FROM_OBSERVED`)**: Nuclei instance segmentation (`rgb2hed` + Otsu + distance-transform watershed) and pruned Delaunay graphs extracted directly from **224 full-resolution 512×512 H&E WSI tiles** downloaded from the NCI GDC Deep Zoom server across 75 slides (`47` survival-matched `TCGA-LUAD` patients). No synthetic cell coordinates or non-lung specimens.
> - **Mechanistic Simulator & Counterfactuals (`PRIOR_HEURISTIC` / `SIMULATED_MECHANISTIC`)**: Lotka-Volterra + 2-compartment PK/PD ODEs (`RK4`) use hand-specified priors (not fitted to longitudinal tumor burden, which is absent in GDC/cBioPortal). Local SVD Jacobian identifiability checks expose parameter equifinality.
> - **Offline RL (`SIMULATOR_TRAINED`)**: Discrete CQL(H) (`observable` vs `oracle` states) and Fitted Q-Evaluation (FQE) are trained and audited strictly on **simulator-generated transitions**, because GDC treatment logs contain no per-cycle tumor measurements.

## Remediation Tickets Implemented (`phase2-remediation`)
* **`ATHENA-101`**: Replaced synthetic cell graphs & WDBC breast morphometry with genuine H&E WSI nuclei segmentation and Delaunay spatial graphs (`packages/athena_vision`).
* **`ATHENA-102`**: Rebuilt cohort harmonization (`packages/athena_data`) with strict LUAD histology filtering, exact `submitter_id == patientId` crosswalk (`crosswalk_audit.csv`, `cohort_exclusions.csv`, `missingness_report.csv`), and zero silent default imputation.
* **`ATHENA-103`**: Redesigned L0–L4 survival benchmarks (`packages/athena_experiments`) around observed overall survival (`os_time_days`, `os_event`), nested 5-fold patient-level CV with fold-internal imputation/scaling, pooled OOF C-index + 95% bootstrap CIs, and external cross-cohort evaluation (`TCGA-LUAD` $\leftrightarrow$ `CPTAC-LUAD`).
* **`ATHENA-104`**: Separated simulator-trained CQL(H) and FQE (`packages/athena_rl`) from GDC clinical treatment episode metadata, removing hand-written Q-value overrides.
* **`ATHENA-105`**: Reproduced all benchmarks and verified integrity with `pytest`.
* **Phase 2.2 Reproducibility Freeze**:
  * **Statistical Verification (`packages/athena_core`)**: Paired bootstrap $\Delta C$-index tests, Uno's IPCW C-index, Integrated Brier Score from per-fold Cox Breslow $H_0(t)$ vs KM null, IPCW time-dependent AUC ($1\text{y}/2\text{y}/3\text{y}/\text{iAUC}$), and Schoenfeld proportional-hazards diagnostics.
  * **Histopathology Validation (`packages/athena_vision`, `scripts/fetch_monuseg_test.py`)**: Benchmarked classical segmentation against the MoNuSeg 2018 expert-annotated test split (`RationAI/MoNuSeg`, 14 slides, 6,697 GT nuclei) reporting Precision, Recall, F1, PQ, and AJI (`data/processed/monuseg_validation.json`), plus 3-tile within-slide CV and Reinhard stain-normalization sensitivity across 224 TCGA-LUAD tiles.
  * **Cohort & Simulator RL Stability (`packages/athena_data`, `packages/athena_rl`, `packages/athena_experiments`)**: Full 8-source SHA-256 manifest + crosswalk reconciliation, 5-seed CV stability, Stage I-II vs III-IV stratification, complete-case vs missing-indicator sensitivity, 5-seed CQL + FQE evaluation with matched paired TTP comparisons, Q-margin / seed-disagreement uncertainty, failure-case analysis, and 5-regime mechanistic prior sensitivity.
* **Phase 2.3 Evaluation Hardening & External Validation**:
  * **RL Horizon Consistency (`packages/athena_rl`)**: Marked both progression and horizon boundary (`k == N_CYCLES - 1`) as terminal (`done = 1.0`) and included normalized `time_remaining` in the state vector so Bellman targets match finite-horizon Monte Carlo returns; retrained all 5 seeds (`42..46`).
  * **Stage-Only, Calibration & IBS Uncertainty (`packages/athena_core`, `packages/athena_experiments`)**: Added `L0_stage_only` baseline, paired bootstrap $\Delta\text{IBS}$ tests, landmark calibration intercepts/slopes + quartile KM curves (`1y`, `2y`, `3y`), Uno/iAUC 95% CIs inside stage strata, and exploratory labeling (with Bonferroni adjustment) for Schoenfeld rank-correlation checks.
  * **Learned Segmentation & Independent External Cohort (`packages/athena_vision`, `packages/athena_data`, `scripts/fetch_phase23_external.py`)**: Trained `TinyNucleiUNet` on `MoNuSeg 2018` train (`37` slides) and compared directly against classical Otsu+watershed on `MoNuSeg 2018` test (`14` slides) + expert GT-mask spatial graph correlation + stain-intensity tercile sensitivity; added zero-shot external survival + calibration transfer on independent **OncoSG LUAD 2020** (`luad_oncosg_2020`, `n = 302`); generated `artifacts/model_card.json` and `artifacts/experiment_card.json`.
* **Phase 2.4 External Validation, Calibration & Policy Reliability**:
  * **2×2 IBS/Calibration Confounder Ablation**: Added Partial-NLL penalty selection (`L0_all_nll`), fold-internal 1-parameter Cox slope recalibration (`L0_all_recalibrated`), and clinical-only meta-Cox (`L3_clin_only_meta`) with paired $\Delta\text{IBS}$ tests to isolate omics vs risk-spread rescaling.
  * **Dual Independent External Cohorts**: Added **MSKCC LUAD 2020** (`luad_mskcc_2020`, `n = 604`) alongside **OncoSG LUAD 2020** (`n = 302`) with calibration-in-the-large, O/E ratios, calibration slopes, external late-fusion transfer, paired $\Delta C/\Delta\text{IBS}$ intervals, and zero-test-leakage invariance tests.
  * **Expanded WSI Scale & RL Audit**: Expanded matched TCGA-LUAD full-res H&E slides (`~141` matched patients, up to `6` tiles/slide) with 3-vs-6 tile sampling and light-vs-dark hematoxylin shift evaluations, plus Polyak EMA target updates, 5-seed Q-ensemble evaluation, pairwise dose L1 discrepancy, and behavior-support FQE error stratification.

## Quickstart (Clean-Environment Reproduction)

```powershell
# 0. Fetch external validation splits (MoNuSeg 2018, OncoSG LUAD 2020, MSKCC LUAD 2020, 6-tile TCGA WSI)
python scripts/fetch_monuseg_test.py
python scripts/fetch_phase23_external.py
python scripts/fetch_phase24_external.py

# 1. Run Phase 2.4 full benchmark, MoNuSeg Otsu vs TinyUNet, OncoSG+MSKCC transfer & cards
python scripts/run_experiment.py

# 2. Run leakage, scientific, and API integration tests
python -m pytest -p no:langsmith -p no:logfire -v

# 3. Launch the ATHENA FastAPI Gateway + Observatory UI
python -m uvicorn athena_api.main:app --app-dir apps/api --host 127.0.0.1 --port 8000
```
