# ATHENA Phase 2.4 — Scientific Conclusions, Negative Findings & Known Limitations

**Release Tag**: `v2.4-research-freeze`  
**Frozen Commit (`main`)**: `3e93b5f312dc82b33d69ed7362856127d997e356`  
**Artifact Provenance**: Derived exclusively from [ablation_benchmark_report.json](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/artifacts/ablation_benchmark_report.json), [model_card.json](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/artifacts/model_card.json), [experiment_card.json](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/artifacts/experiment_card.json), and [raw_data_manifest.json](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/data/manifests/raw_data_manifest.json).

> [!IMPORTANT]
> **Clinical Non-Validation Statement**: ATHENA v2.4 is a research prototype. It is **not** clinically validated, and no model output, counterfactual curve, or RL dosing policy should be interpreted as clinical treatment guidance or an individually validated patient digital twin.

---

## 1. Core Scientific Conclusions

### Conclusion 1 — Omics does not yet establish incremental prognostic value over clinical covariates
On the pooled TCGA-LUAD + CPTAC-LUAD cohort ($N=507$ profiled patients, `162` OS events; KM null IBS `0.1961`):

| Model Tier | Pooled OOF Harrell's C (95% CI) | Uno C | IBS |
| :--- | :--- | :--- | :--- |
| `L0_stage_only` | `0.6696` (`[0.6271, 0.7114]`) | `0.6408` | `0.1890` |
| `L0_all` (C-index L2 selection) | `0.6875` (`[0.6429, 0.7282]`) | `0.6578` | `0.1928` |
| `L0_all_nll` (NLL L2 selection) | `0.6846` (`[0.6388, 0.7260]`) | `0.6567` | `0.1796` |
| `L0_all_recalibrated` | `0.6875` (`[0.6429, 0.7282]`) | `0.6578` | `0.1788` |
| `L3_clin_only_meta` | `0.6878` (`[0.6429, 0.7286]`) | `0.6583` | `0.1822` |
| `L2_all` (20-gene + pathways) | `0.5577` (`[0.5111, 0.6076]`) | `0.5320` | `0.1959` |
| `L3_all` (clinical + omics meta-Cox) | `0.6959` (`[0.6533, 0.7355]`) | `0.6598` | `0.1816` |

- **Negative Discrimination Finding**: `L3_all` vs `L3_clin_only_meta` shows no significant improvement in Harrell's C ($\Delta C = +0.0082$, 95% CI `[-0.0082, 0.0252]`, $p=0.329$), nor against `L0_all` ($\Delta C = +0.0085$, `[-0.0078, 0.0258]`, $p=0.303$).
- **Calibration / Scale Confounder Resolved**: The earlier apparent IBS gain of `L3_all` over `L0_all` ($\Delta\text{IBS} = -0.0112$, $p=0.0025$) is explained by coefficient shrinkage under scale-invariant C-index L2 selection in `L0_all`. Switching to NLL penalty selection (`L0_all_nll`, $\Delta\text{IBS} = -0.0132$, $p=0.0100$) or linear recalibration (`L0_all_recalibrated`, $\Delta\text{IBS} = -0.0140$, $p=0.0125$) achieves equivalent or better IBS without omics (`L3_all` vs `L3_clin_only_meta` $\Delta\text{IBS} = -0.0006$, $p=0.5325$).

---

### Conclusion 2 — External generalization splits ranking performance from calibration transportability
Trained on TCGA + CPTAC LUAD ($N=507$) and tested zero-shot on two non-overlapping external cohorts:

- **OncoSG-LUAD (`302` sequenced; KM null IBS `0.1860`)**:
  - `stage_only`: C = `0.6830`, IBS = `0.1899`
  - `clinical`: C = `0.7136`, IBS = `0.2004`
  - `clinical_nll_penalty`: C = `0.7120`, IBS = `0.1835` ($\Delta\text{IBS} = -0.0169$, $p=0.0167$ vs `clinical`)
  - `combined_concat`: C = `0.6800`, IBS = `0.1811` ($\Delta C = -0.0336$, $p=0.044$ vs `clinical`)
  - `combined_late_fusion`: C = `0.7137`, IBS = `0.1820` ($p=0.5633$ vs `clinical_nll_penalty` IBS)
- **MSKCC-LUAD (`n=604`, `45` events; KM null IBS `0.0474`)**:
  - `stage_only`: C = `0.7100`, IBS = `0.0744`
  - `clinical`: C = `0.7567`, IBS = `0.0827`
  - `clinical_nll_penalty`: C = `0.7600`, IBS = `0.0717` ($\Delta\text{IBS} = -0.0110$, $p=0.0$)
  - `combined_concat`: C = `0.6950` ($\Delta C = -0.0621$, $p=0.043$ vs `clinical`)
  - `combined_late_fusion`: C = `0.7440`, IBS = `0.0745`
  - **Baseline-Hazard Shift**: Despite strong discrimination (`0.760`), the lower external event rate (`45/604`) induces substantial absolute-risk miscalibration (`365d` `observed_expected_event_ratio = 0.1175`; `km_obs_surv = 0.9873` vs `mean_pred_surv = 0.8922`), raising every model's IBS above the `0.0474` KM null. Transporting baseline survival $S_0(t)$ must therefore be studied separately from patient ranking.

---

### Conclusion 3 — Histopathology segmentation improves without downstream survival gain, and image features fail under stain shift
- **MoNuSeg 2018 Benchmark (`14` test slides, `6,697` GT nuclei)**:
  - Classical Otsu + Watershed: `F1 = 0.6043`, `PQ = 0.4387`, `AJI = 0.5411` (`10,477` predicted nuclei; over-segmentation bias).
  - `TinyNucleiUNet`: `F1 = 0.6735`, `PQ = 0.4956`, `AJI = 0.5435` (`9,493` predicted nuclei).
- **TCGA-LUAD Matched WSI Survival (`n=141`, `44` events; `169` slides / `999` valid tiles up to `6` tiles/slide)**:
  - OOF C-index: `L0_wsi_sub = 0.6908`, `L1a_wsi_morph = 0.5818`, `L1b_wsi_graph = 0.5576`, `L3_wsi = 0.6930`, `L4_wsi = 0.6759`.
  - Switching segmentation to `TinyNucleiUNet` does not meaningfully alter WSI survival discrimination (`L1a_wsi_unet_morph = 0.5790`, `L1b_wsi_unet_graph = 0.5690`).
  - Increasing sampling from `3` to `6` tiles/slide does not yield a significant C-index difference (`+0.0133`, $p=0.666$ for `L1a`; `+0.0149`, $p=0.604$ for `L1b`).
- **Stain-Shift Failure (`median_hematoxylin_cutoff = 0.1012`)**:
  - Cross-stain train/test splits collapse to near chance: `light_to_dark_L1a = 0.4812` (`n=70`), `dark_to_light_L1a = 0.4789` (`n=71`), `light_to_dark_L1b = 0.4864`, `dark_to_light_L1b = 0.5174`. Current morphology and Delaunay graph summaries are highly domain-shift sensitive across tissue-source staining intensity (`mean = 0.0999`, `sd = 0.0304`, `IQR = 0.04`).

---

### Conclusion 4 — Offline RL reflects finite-horizon simulator assumptions, not clinical treatment evidence
Evaluated over `5` random seeds (`42..46`) under corrected finite-horizon terminal transitions (`done=1.0` at $k=24$, explicit `time_remaining` state, Polyak target EMA $\tau=0.02$):

- `CQL[observable]` (`SIMULATOR_TRAINED`): simulated TTP = `169.2 ± 25.8d`, FQE MAE = `2.268 ± 1.162`, exact-action disagreement across seeds = `0.855`, `pairwise_seed_mean_dose_l1 = 0.1213`, `Ensemble5` TTP = `169.9d`.
- `CQL[oracle]` (`SIMULATOR_TRAINED`): simulated TTP = `217.2 ± 39.2d`, FQE MAE = `2.873 ± 1.325`, exact-action disagreement = `0.8503`, `pairwise_seed_mean_dose_l1 = 0.108`, `Ensemble5` TTP = `227.8d`.
- Paired `oracle - observable` difference = `+48.055d` (`[40.98, 54.67]`, $p=0.0$).
- **Limitations**: GDC clinical logs (`1,530` episodes) contain drug metadata without per-cycle tumor burden measurements (`SIMULATED_MECHANISTIC` ODE parameters carry `PRIOR_HEURISTIC` unidentifiable ranges). High cross-seed action disagreement stems from small Q-margins over adjacent doses, and FQE errors concentrate in low-support regimes.

---

## 2. Explicit Inventory of Negative Findings & Known Limitations
1. **No Multimodal Survival Breakthrough Yet**: Adding 20-gene + pathway features hurts naive concatenation externally (OncoSG $\Delta C = -0.0336, p=0.044$; MSKCC $\Delta C = -0.0621, p=0.043$) and adds zero significant gain under regularized late fusion.
2. **Stage Drives Clinical Discrimination**: Extra clinical variables beyond Stage yield non-significant full-cohort $\Delta C = +0.0179$ ($p=0.184$) internally, though significant on OncoSG ($\Delta C = +0.0306, p=0.006$).
3. **WSI Morphological Proxies Lack Biological Validation**: Small/round/elongated nuclei classes lack immunohistochemical ground truth, micron-per-pixel spatial calibration is absent, and slide-level survival models fail out-of-distribution stain transfer.
4. **Exploratory PH Diagnostics**: Unadjusted Schoenfeld rank correlations lack power in small event subsets (`N=44` WSI subset) and do not establish proportional hazards.
5. **Unidentifiable Single-Patient Mechanistic ODE**: Clonal sensitivity/resistance parameters cannot be uniquely inverted from scalar or absent clinical burden trajectories (`PRIOR_HEURISTIC` warning retained in [ablation_benchmark_report.json](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/artifacts/ablation_benchmark_report.json)).
