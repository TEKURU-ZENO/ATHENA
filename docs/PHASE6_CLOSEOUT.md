# ATHENA Phase 6 Closeout Report
## Causal Inference, Treatment Dynamics & Policy Research (`P6.0`–`P6.5`)

- **Status**: All 6 Phase 6 Stages (`P6.0`–`P6.5`) Implemented, Artifact-Backed, and Gate-Verified
- **Baseline Anchor**: `v5.1-phase5-hardened` (`4e6e73a7b3fc955d84f6ebbd222a77fa1e99139d`, preserving `v2.4`, `v3.0`, `v4.0`, `v5.0` verdicts untouched)
- **Active Capability Gates (4 / 10)**: `CAUSAL_ESTIMATION_RESEARCH_READY`, `LONGITUDINAL_STATE_FORECAST_VALIDATED`, `RESEARCH_ASSISTANT_RESTRICTED`, `SURVIVAL_TRANSPORT_VALIDATED`
- **Locked Capability Gates (6 / 10)**:
  - `CAUSAL_ESTIMATION_VALIDATED` (`PARTIAL_REFUSAL_ONLY` — empirical clinical causal inference awaits controlled-access longitudinal dosing/confounder cohorts)
  - `POLICY_EVALUATION_VALIDATED` (`LOCKED_SCIENTIFIC_FAILURE` — support-constrained CQL improved over MTD/AT50 but failed non-inferiority vs `CONST_0.25` and cross-seed stability)
  - `PATHOLOGY_PHENOTYPING_VALIDATED`, `SPATIAL_REPRESENTATION_VALIDATED`, `MECHANISTIC_INFERENCE_VALIDATED`, and `SCIENTIFIC_AUTONOMY_ENABLED` (`LOCKED_GLOBAL_WS5`, `HTTP 423`)

---

## 1. Stage-by-Stage Empirical Results (`P6.0`–`P6.5`)

| Stage | Modules / Artifacts | Verified Outcome |
| :--- | :--- | :--- |
| **`P6.0`** | `packages/athena_causal/estimands.py`, `configs/hypotheses/P6-H1.1.yaml`, `configs/capabilities/CAUSAL_ESTIMATION_RESEARCH_READY.yaml`, `docs/PHASE6_RESEARCH_CHARTER.md`, `docs/PHASE6_DATA_ACQUISITION_TRACKER.md` | Typed `CausalEstimand` & `TargetTrialSpecification` with canonical SHA-256 lock; blocks missing confounders, unchecked overlap, or consumed holdouts pre-execution; separates `CAUSAL_ESTIMATION_RESEARCH_READY` from `CAUSAL_ESTIMATION_VALIDATED`. |
| **`P6.1`** | `athena_causal/{target_trial,propensity,weighting,doubly_robust,sensitivity,diagnostics}.py`, `artifacts/p6_h1_1_causal_target_trial_report.json` | **`PASSED`**: Known-ground-truth AIPW abs error = **`0.005`** (`<= 0.06`), TMLE & OW balanced (`max|SMD| < 0.15`), negative control passed, competing-risk CIF & E-value/$\Gamma^*$ computed; **`100%` (`3/3`) refusal rate** on immortal-time bias, positivity collapse, and prevalent-user probes; real GDC observational audit honestly returned **`INSUFFICIENT_DATA`**. |
| **`P6.2`** | `packages/athena_causal/marginal_structural.py`, `artifacts/p6_h2_1_longitudinal_msm_report.json` | **`PASSED`**: On Robins treatment-confounder feedback DGP (`n=1,200`, 4 intervals), stabilized longitudinal MSM error = **`0.0462`** (`<= 0.08`) vs naive conditioned regression error = **`0.1442`** (>3× bias reduction), with `q95`/`q99`/`q100` weight-truncation sensitivity, sequential ESS, and irregular-visit CV diagnostics. |
| **`P6.3`** | `packages/athena_rl/{simulator_audit,support}.py`, `artifacts/p6_h3_1_simulator_audit.json` | Decomposed reward into efficacy, toxicity, burden, and survival terms; baseline sweep confirmed `CONST_0.25` dominates legacy return; reward & resistance ablations logged; legacy dataset state-action support coverage = **`77.14%`**; historical `H4.2`/`H4.3`/`P5-H5.1` preserved. |
| **`P6.4`** | `packages/athena_rl/{offline_evaluation,conservative_policy,uncertainty}.py`, `artifacts/p6_h4_1_ope_evaluation.json` | Rebuilt support-logged offline dataset covering all 5 doses; evaluated IS (`14.51`), WIS (`8.88`), Doubly Robust OPE (`12.47`), and finite-horizon FQE (`7.84`) against true MC return (`13.43`). Support-constrained CQL failed two non-degenerate criteria vs `CONST_0.25` (`17.73`, paired 95% CI `[-5.97, -2.34]`, cross-seed disagreement `0.281 > 0.25`) -> **`POLICY_EVALUATION_VALIDATED` remains honestly `LOCKED_SCIENTIFIC_FAILURE`**. |
| **`P6.5`** | `apps/api/athena_api/main.py` (`/api/v1/causal/target-trial`, `/api/v1/policy/simulator-audit`), `apps/web/public/index.html` | XSS-safe (`createSafeEl`/`textContent` only, zero `innerHTML`) Phase 6 Causal & Policy Research Workbench displaying target-trial spec, DAG edges, SMD/ESS/$\Gamma^*$, MSM summary, simulator reward decomposition, support coverage, OPE intervals, and non-clinical warnings. |

---

## 2. Post-Phase-6 Map: Partially Done & Untouched Tasks

### Partially Done (Implemented as Research-Validated Pipelines / Baselines; Not Yet Scaled to Clinical Validation)
- **Target-Trial Emulation on Real Clinical Treatment Cohorts (`P6.1` / `CAUSAL_ESTIMATION_VALIDATED`)**: All estimators (IPTW, OW, IPCW, AIPW, TMLE, RMST, competing-risk CIF, $\Gamma^*$ sensitivity, E-value, negative controls) and bias detectors are verified on known-ground-truth benchmarks and refuse unsupported GDC records; real-world observational causal estimation remains blocked by missing dated dosage/performance-status confounders in GDC.
- **Longitudinal MSMs on Real Serial Clinical Cohorts (`P6.2`)**: Stabilized sequential IPTW+IPCW MSMs, truncation sensitivity, sequential positivity/ESS, and irregular-visit diagnostics are verified on synthetic Robins feedback DGPs, but real clinical longitudinal time-varying dosing+burden trajectories remain unavailable.
- **Offline Policy Learning & Simulator Redesign (`P6.3` / `P6.4` / `POLICY_EVALUATION_VALIDATED`)**: Reward decomposition, ablations, support-logged dataset, IS/WIS/DR-OPE/FQE, low-support abstention, and misspecification testing are complete; `SupportConstrainedCQL` still trails `CONST_0.25` (`[-5.97, -2.34]`) with cross-seed disagreement `0.281`, so `POLICY_EVALUATION_VALIDATED` remains locked (no reward gaming).
- **Interactive Rich Charts in Phase 6 Web Workbench (`P6.5`)**: All Phase 6 data sections (Target-Trial spec, DAG edges, SMD/ESS/$\Gamma^*$, MSM, reward decomposition, support coverage, OPE estimates & blockers) render XSS-safely in `index.html`; interactive SVG/Canvas DAG graphs, Love plots, propensity overlap histograms, and interactive tipping-point sliders can be layered on top in Phase 8's Unified Research Observatory.
- **Execution Sandbox Containerization (Phase 5 Finding D)**: Child-process `sitecustomize` hooks block sockets, subprocess spawns, and writes outside `tmpdir` (tested adversarially), but true OCI/Docker + `seccomp`/`AppArmor` kernel isolation is still needed before running untrusted arbitrary code.
- **Release Signing & Full-Data CI**: SHA-256 attestations are generated and verified cleanly; GPG/Sigstore signing and a self-hosted full-data CI runner (for gitignored WSI PNGs and PanNuke/MoNuSAC parquets) remain pending infrastructure setup.

### Untouched (Explicitly Scheduled for Phases 7–9 or Controlled-Access External Data)
- **Phase 7 — Multiscale Biological Intelligence & Patient-State Integration (`P7.0`–`P7.4`)**: Unified biological ontology, missing-modality-aware multimodal fusion, formal latent-state $p(z_t, \theta \mid E_{1:t}, M)$ evolution, pathway-TME network modelling, and multiscale cross-modal validation.
- **Phase 8 — Independent Validation, Unified Research Observatory & Scientific Release (`P8.0`–`P8.2`)**: Six dedicated Observatory workspaces (Biological, Molecular, Patient-State, Mechanistic, Experiment Studio, Research Intelligence), researcher access control/audit logs, and manuscript reproducibility packages.
- **Phase 9 — Conditional Scientific Autonomy (`P9.0`–`P9.1` / `SCIENTIFIC_AUTONOMY_ENABLED`)**: Permanently gated behind independent validation of `WS1`–`WS4` and adversarial security review (`HTTP 423` preserved).
- **External Controlled-Access Data Acquisitions (`docs/PHASE6_DATA_ACQUISITION_TRACKER.md`)**:
  - Controlled-access NSCLC clinical trial IPD with serial quantitative RECIST + dated dosing (Project Data Sphere / Vivli / YODA / GENIE BPC) for `MECHANISTIC_INFERENCE_VALIDATED` and `CAUSAL_ESTIMATION_VALIDATED`.
  - Independent non-consumed lung-only multi-class pathology benchmark & native SVS `MPP` headers for `PATHOLOGY_PHENOTYPING_VALIDATED` and `SPATIAL_REPRESENTATION_VALIDATED`.
  - Adequately powered ($\ge 60$ `S_eval` events) non-overlapping external LUAD survival cohort for a second confirmatory survival transport pass.
