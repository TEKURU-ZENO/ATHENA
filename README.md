# ATHENA — Adaptive Therapeutic & Health Intelligence through Evidence, Neurobiology and Autonomous Reasoning

ATHENA is a multimodal computational oncology laboratory and digital patient twin platform validated strictly on **real-world external public oncology datasets** (`NCI Genomic Data Commons CPTAC-3`, `NCI GDC TCGA-LUAD`, `cBioPortal LUAD PanCanAtlas/CPTAC somatic mutations`, and `UCI WDBC FNA nuclear morphometry`) with **zero synthetic data** in framework validation.

## Architectural Spine (Engines I–VIII)

1. **Engine I — Medical Computer Vision & Spatial Pathology (`packages/athena_vision`)**:
   - Macroscopic volumetric lesion burden & morphological radiomics (`z_anat`).
   - Microscopic Delaunay Tumor Microenvironment (TME) cellular spatial graphs ($\mathcal{G}_{\text{TME}} = (\mathcal{V}_{\text{cell}}, \mathcal{E}_{\text{spatial}})$, $r \le 50\,\mu\text{m}$) processed with Graph Attention Networks (`GATv2Conv`).
2. **Engine II — Pathway-Constrained Molecular Omics (`packages/athena_omics` & `packages/athena_knowledge`)**:
   - Maps 20 somatic driver mutations (`EGFR`, `KRAS`, `TP53`, `STK11`, `KEAP1`, `ALK`, `BRAF`, `PIK3CA`, `MET`, `ERBB2`, `NF1`, `RB1`, `CDKN2A`, `SMARCA4`, `ATM`, `PTEN`, `ARID1A`, `NFE2L2`, `RBM10`, `SETD2`), Tumor Mutational Burden (TMB), and Fraction Genome Altered (FGA) onto 8 canonical Reactome/KEGG signaling pathways and a PrimeKG/OncoKB drug-target substrate.
3. **Engine III — Genomic-Guided Cross-Attention Fusion (`packages/athena_multimodal`)**:
   - Pathway-level genomic tokens act as semantic queries $Q = X_{\text{gen}} W_Q$ over spatial histology context tokens $K = H_{\text{WSI}} W_K, V = H_{\text{WSI}} W_V$, regularized by Variable-Rate Modality Dropout ($p_{\text{drop}} \in [0.1, 0.3]$) and paired InfoNCE contrastive alignment.
4. **Engine IV — Dynamic Patient Twin & Conformal Uncertainty (`packages/athena_twin` & `packages/athena_core`)**:
   - Formal patient state $\mathcal{S}_t = \langle z_{\text{anat}}(t), z_{\text{mol}}(t), z_{\text{cell}}(t), x_{\text{clin}}(t), \hat{\theta}_{\text{bio}}(t), u_t \rangle$ with Non-Exchangeable Conformalized Quantile Regression (CQR) time-weighted intervals ($1-\alpha = 0.90$).
5. **Engine V & VI — Multi-Scale Biological Simulator & Counterfactual Lab (`packages/athena_simulation`)**:
   - Coupled Two-Compartment Pharmacokinetics (PK), Hill Equation Pharmacodynamics (PD), and Generalized Lotka-Volterra competitive clonal evolution ODEs ($\frac{dS}{dt}, \frac{dR}{dt}$) with paired-seed Monte Carlo uncertainty propagation.
6. **Engine VII — Offline Conservative Q-Learning (`packages/athena_rl`)**:
   - Conservative Q-Learning (CQL) with quadratic clonal resistance penalty $-[R(t)/(S(t)+R(t))]^2$ and gradient-based state attribution explainability.
7. **Engine VIII — Research Orchestrator & L0–L6 Ablation Ladder (`packages/athena_experiments`)**:
   - Automated patient-level split verification, L0–L6 ablation benchmarking, cross-cohort generalization (`TCGA-LUAD` $\rightarrow$ `CPTAC-LUAD`), and the flagship Killer Experiment.

## Quickstart Commands

```powershell
# 1. Fetch & verify real external datasets (NCI GDC + cBioPortal + UCI WDBC)
python scripts/fetch_real_external_cohorts.py

# 2. Run the full L0-L6 ablation benchmark & Killer Experiment
python scripts/run_experiment.py

# 3. Run unit, scientific, leakage, and API integration tests
pytest

# 4. Launch the ATHENA FastAPI Gateway + 3D WebGL Observatory UI
python -m uvicorn athena_api.main:app --app-dir apps/api --host 127.0.0.1 --port 8000
```
