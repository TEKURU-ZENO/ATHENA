# ATHENA Phase 3 Research Charter — Biological Intelligence & Mechanistic Validation

**Baseline Freeze**: `v2.4-research-freeze` (`main` @ `3e93b5f312dc82b33d69ed7362856127d997e356`)  
**Central Research Question**: *Can ATHENA move from learning statistical associations in observational oncology data to discovering, calibrating, testing, and explaining traceable mechanistic hypotheses about tumour behaviour under explicit external validation?*

---

## Hard Governance Prerequisite (Traceability Gate)

> [!CAUTION]
> **No Reasoning-Layer Expansion Before Mechanistic Traceability**: Workstream 5 (automated hypothesis generation and explanatory intelligence) **must not** be built out into persuasive natural-language or autonomous agentic syntheses until Workstreams 1–4 demonstrate calibrated uncertainty, measurable identifiability bounds, and external empirical grounding. Every claim produced by ATHENA must remain strictly bound to `OBSERVED_EXTERNAL`, `DERIVED_FROM_OBSERVED`, `PRIOR_HEURISTIC`, `SIMULATED_MECHANISTIC`, or `SIMULATOR_TRAINED` provenance.

---

## Workstream Hypotheses & Falsifiable Acceptance Criteria

### Workstream 1 — Biological Histopathology Representation
*Replacing uncalibrated heuristic morphology with compartment-aware, stain-invariant biological phenotypes.*

- **Hypothesis H1.1 (Stain Invariance)**: Stain-normalized and stain-invariant self-supervised/compartment representations reduce cross-stain survival degradation relative to the Phase 2.4 baseline (`light<->dark` C-index `0.4789–0.5174`).
  - *Acceptance Criterion*: Holdout cross-stain transfer across median hematoxylin split retains Uno/Harrell's $C \ge 0.60$ (or paired $\Delta C > +0.05$ over raw Otsu/Delaunay baseline, $p < 0.05$) with intra-slide TSS stain variance reduced below $10\%$ in feature space.
- **Hypothesis H1.2 (Tumour-Stroma Compartments & Spatial Phenotypes)**: Explicit segmentation of epithelial tumour nests, stroma, necrosis, and immune infiltrates—validated against public immunohistochemistry/pan-nuclear annotations—produces reproducible spatial metrics across tiles.
  - *Acceptance Criterion*: Verified compartment/phenotype F1/PQ benchmark against annotated multi-class pathology datasets; spatial features retain rank stability across independent tile samples ($\text{Pearson } r \ge 0.85$ across 3-tile vs full-slide means for composite contact features, improving from `0.857` / `0.564` raw-vs-Reinhard baseline).

### Workstream 2 — Mechanistic Model Calibration & Identifiability
*Moving longitudinal tumor dynamics from uncalibrated priors to bounded inverse modeling.*

- **Hypothesis H2.1 (Longitudinal Trajectory Calibration)**: Fitting the clonal competition + PK/PD ODE system to real serial RECIST/lesion/ctDNA/volumetric clinical oncology datasets constrains posterior growth and resistance rates better than uniform `PRIOR_HEURISTIC` sampling.
  - *Acceptance Criterion*: Acquisition and checksum-manifested ingestion of longitudinal clinical tumor-burden trajectories (with cycle timestamps and dosing regimens); held-out trajectory RMSE beats persistence/linear baselines, with out-of-sample conformal prediction intervals achieving empirical coverage within $\pm 5\%$ of nominal $(1-\alpha)$.
- **Hypothesis H2.2 (Practical Identifiability & Uncertainty Quantification)**: Structural sensitivity analysis identifies which parameters are observable from sparse longitudinal clinical scans versus structurally non-identifiable.
  - *Acceptance Criterion*: Profile likelihood and Fisher Information / condition-number diagnostics published per cohort dataset; identifiable composite parameters reported with posterior credible intervals, while non-identifiable parameters remain explicitly flagged and marginalized rather than point-estimated.

### Workstream 3 — Multimodal Representation & Calibrated Transportability
*Separating discriminative biological representation from baseline hazard transportability.*

- **Hypothesis H3.1 (Calibrated Risk Transportability)**: Baseline hazard recalibration / density-ratio adaptation resolves event-rate shifts such as MSKCC-LUAD (`observed_expected_event_ratio = 0.1175`, IBS `0.0717` vs KM null `0.0474`) without altering training-cohort discrimination.
  - *Acceptance Criterion*: External transfer (`TCGA+CPTAC -> OncoSG` and `MSKCC`) achieves IBS strictly below each external cohort's KM null IBS, paired with landmark `calibration_slope` $\in [0.80, 1.25]$ and `observed_expected_event_ratio` $\in [0.85, 1.15]$ at 1-year and 2-year horizons using pre-specified unlabeled or baseline-rate adaptation protocols.
- **Hypothesis H3.2 (True Multimodal Complementarity)**: Incorporating full-transcriptome pathway activity, copy-number burden, or calibrated pathology embeddings yields reproducible discrimination improvement beyond clinical covariates (`L3_clin_only_meta` C = `0.6878` internally, `0.7136` OncoSG, `0.7567` MSKCC).
  - *Acceptance Criterion*: Prespecified paired bootstrap achieves $\Delta C > 0$ with two-sided $p < 0.05$ on **both** pooled internal OOF CV and **at least one** non-overlapping external cohort simultaneously without worsening IBS. If negative again, publish negative result rather than tuning post hoc.

### Workstream 4 — Causal Assumptions & Counterfactual Treatment Evaluation
*Making treatment-effect assumptions explicit and gating any RL policy evaluation on verifiable support.*

- **Hypothesis H4.1 (Explicit Identification & Sensitivity Bounds)**: Counterfactual survival/trajectory estimates remain robust or bounded under sensitivity analysis for unmeasured confounding (e.g., unobserved resistance burden or performance status).
  - *Acceptance Criterion*: Formal DAG + positivity/overlap diagnostics computed per treatment regime; sensitivity curves (Rosenbaum/marginal sensitivity parameter $\Gamma$) quantify at what level of unmeasured confounding treatment recommendations flip sign.
- **Hypothesis H4.2 (Policy Stability & Support-Aware OPE)**: Behavior-regularized policies evaluated via doubly robust / support-aware off-policy evaluation eliminate high cross-seed action oscillation (`0.855` disagreement in Phase 2.4) before being compared against clinical standards of care.
  - *Acceptance Criterion*: Cross-seed action disagreement $< 0.25$ on well-supported states; policy improvements rejected automatically whenever effective sample size (ESS) or importance-weight clipping drops below prespecified safety thresholds.

### Workstream 5 — Traceable Scientific Intelligence *(Activated Only After WS1–WS4 Gates Pass)*
*Structured hypothesis generation, simulation auditing, and falsification.*

- **Hypothesis H5.1 (Hypothesis-Test-Revision Loop)**: Given a discrepant external cohort or subset residual (e.g., Stage III–IV discrimination drop or baseline hazard shift), the reasoning engine proposes parameterized mechanistic/statistical hypotheses, executes pre-registered counterfactual/ablation checks, and retains provenance-linked evidence.
  - *Acceptance Criterion*: 100% of claims trace via automated CI schema checks to hashed raw manifests, code commits, and paired statistical test records; blinded expert evaluation confirms zero unsupported causal or clinical claims in generated reports.

---

## Pre-Implementation Checklist for Phase 3 Kickoff
Before writing feature code for any Phase 3 module:
1. Verify `v2.4-research-freeze` tag integrity (`git show v2.4-research-freeze`) and frozen environment parity ([environment_freeze.txt](file:///c:/Users/Dev%20Mehta/Desktop/ATHENA/artifacts/environment_freeze.txt)).
2. Select and pre-register the target longitudinal clinical dataset (Workstream 2) and multi-class/pan-nuclear pathology benchmark (Workstream 1) in `data/manifests/` before running feature experiments.
3. Require paired baseline comparisons against Phase 2.4 `L0_stage_only`, `L0_all_nll`, and `L3_clin_only_meta` on every downstream PR.
