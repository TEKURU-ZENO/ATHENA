# ATHENA Phase 6 — Master Technical Blueprint
## Causal Inference, Treatment Dynamics & Policy Research (`P6.0`–`P6.5`)

- **Document Status**: Pre-Implementation Engineering Specification (`v6.0-plan`)
- **Prerequisite Baseline**: Phase 5.1/5.2 Release, Security & Execution Hardening (`v5.1-phase5-hardened`)
- **Execution Order**: Strict staged dependency chain `P6.0 -> P6.1 -> P6.2 -> P6.3 -> P6.4 -> P6.5` (no RL training before `P6.3` simulator & reward audit passes)

---

## 1. Repository Module Evolution (Preserving Existing Boundaries)

```text
packages/
├── athena_contracts/
│   └── + CausalEstimand, TargetTrialSpecification, CausalAnalysisReport,
│         LongitudinalCausalTimeline, SimulatorRewardAudit, OPEEvaluationReport
├── athena_causal/
│   ├── __init__.py               # Preserves H4.1 refusal probes & safety gates
│   ├── estimands.py              # P6.0: ATE, ATT, RD/RR, RMST diff, DTR value contracts
│   ├── target_trial.py           # P6.1: eligibility, time-zero alignment, immortal-time & prevalent-user detectors
│   ├── propensity.py             # P6.1: propensity models, overlap/positivity trimming, SMD balance, ESS
│   ├── weighting.py              # P6.1: stabilized IPTW, overlap weighting, IPCW censoring weights
│   ├── doubly_robust.py          # P6.1: AIPW, TMLE, standardized outcome models, competing risks
│   ├── sensitivity.py            # P6.1: Rosenbaum Gamma, E-value, tipping-point & negative-control checks
│   ├── marginal_structural.py    # P6.2: sequential stabilized weights, MSMs, weight truncation, irregular visits
│   └── diagnostics.py            # P6.1/P6.2: auditable CausalAnalysisReport builder
├── athena_rl/
│   ├── __init__.py               # Preserves finite-horizon CQL & FQE history
│   ├── simulator_audit.py        # P6.3: reward decomposition, unit/discounting checks, constant/obs baselines, ablations
│   ├── support.py                # P6.3/P6.4: state-action coverage, unsupported region detection, support masks
│   ├── offline_evaluation.py     # P6.4: IS, WIS, Doubly Robust OPE, consistent finite-horizon FQE
│   ├── conservative_policy.py    # P6.4: support-constrained policies + explicit low-support abstention
│   └── uncertainty.py            # P6.4: patient-level bootstrap CIs, multi-seed stability, misspecification stress tests
└── athena_registry/
    └── + CAUSAL_ESTIMATION_RESEARCH_READY capability gate (separate from CAUSAL_ESTIMATION_VALIDATED)

apps/
├── api/athena_api/main.py        # P6.5: read-only & pre-registered causal/OPE inspection endpoints
└── web/public/index.html         # P6.5: XSS-safe target-trial, DAG, overlap, SMD, reward & support views

docs/
├── PHASE6_RESEARCH_CHARTER.md
├── PHASE6_MASTER_BLUEPRINT.md
└── PHASE6_DATA_ACQUISITION_TRACKER.md (formalizing DUA workflow from PHASE5_DATA_ACCESS_PROTOCOL.md)
```

---

## 2. Stage-by-Stage Implementation Plan & Exit Criteria

### Stage `P6.0` — Governance & Causal Estimand Reset (`P6-001`–`P6-015`)
- **Deliverables**:
  - `PHASE6_RESEARCH_CHARTER.md`, frozen Phase 5.1 attested snapshots, reconciled memory ledger.
  - Typed Pydantic contracts in `athena_contracts`: `CausalEstimand`, `TargetTrialSpecification` (eligibility, treatment strategies, assignment time, time zero, follow-up/censoring, baseline & time-varying confounders, competing events, identification assumptions, prohibited causal interpretations).
  - Pre-registration of first target-trial emulation (`configs/hypotheses/P6-H1.1.yaml`) with dataset eligibility & overlap checks.
  - New capability gate `configs/capabilities/CAUSAL_ESTIMATION_RESEARCH_READY.yaml` (distinct from `CAUSAL_ESTIMATION_VALIDATED`).
- **Exit Gate**: A target trial can be completely specified, audited for bias/positivity definitions, and rejected pre-run if identification fields are missing.

### Stage `P6.1` — Target-Trial Emulation Engine (`P6-101`–`P6-123`)
- **Deliverables**:
  - `target_trial.py`: cohort eligibility/exclusion ledger, time-zero alignment, automated **immortal-time bias** and **prevalent-user bias** detectors.
  - `propensity.py` & `weighting.py`: logistic/regularized propensity models, overlap weighting, stabilized IPTW, IPCW censoring weights, post-weighting covariate balance (`SMD < 0.10`), effective sample size (`ESS`), and positivity diagnostics.
  - `doubly_robust.py` & `sensitivity.py`: standardized outcome models, AIPW, TMLE, competing-risk cumulative incidence, patient-level bootstrap 95% CIs, unmeasured-confounding sensitivity ($\Gamma$, tipping-point analysis), and negative-control exposure/outcome checks.
  - `diagnostics.py`: auditable `CausalAnalysisReport` that **auto-refuses** causal effect emission whenever immortal-time bias, positivity collapse, or severe imbalance is detected.
- **Exit Gate**: Known-ground-truth synthetic validation passes (ATE/ATT/RMST recovered within 95% CI) AND real GDC observational probes honestly report refusal/unidentifiability where dosage/timing or positivity fails.

### Stage `P6.2` — Longitudinal Causal Modelling (`P6-201`–`P6-215`)
- **Deliverables**:
  - `LongitudinalCausalTimeline` contract capturing time-varying treatments, time-varying confounders, and observation intervals.
  - `marginal_structural.py`: sequential stabilized IPTW + IPCW weights, marginal structural models, weight truncation sensitivity curves, sequential positivity violation tracking, sequential ESS, competing-risk handling, and irregular-visit observation-process diagnostics.
- **Exit Gate**: Longitudinal MSM and sequential DR estimators pass independent known-ground-truth time-varying-confounding benchmarks and explicitly flag unsupported real longitudinal regimes.

### Stage `P6.3` — Simulator Audit & Redesign (`P6-301`–`P6-316`)
- **Deliverables**:
  - `athena_rl/simulator_audit.py`: formal simulator specification decomposing reward into efficacy, toxicity, tumour burden, and survival terms with verified units and temporal discounting.
  - Action semantics audit (dose bounds, transitions, discontinuation, resistance dynamics, transition variability), full constant-dose (`0.00..1.00`) & observation baseline sweeps, reward/dynamics ablations, and prior-parameter sensitivity analysis.
  - `athena_rl/support.py`: behaviour-dataset state-action coverage map identifying unsupported regions (resolving the `P5-H5.1` finding where bang-bang `MTD`/`AT50` support trapped CQL away from `CONST_0.25`).
  - Pre-registered non-degenerate policy acceptance criteria; all historical `H4.2`/`H4.3` failures preserved immutably.
- **Exit Gate**: Defensible, sensitivity-audited simulator specification & baseline ranking published *before* any new offline RL training starts.

### Stage `P6.4` — Offline Policy Evaluation & Robust Learning (`P6-401`–`P6-417`)
- **Deliverables**:
  - `offline_evaluation.py`: rebuilt offline dataset support audit, state-action coverage, ESS by policy/subgroup, IS, WIS, Doubly Robust OPE, and terminal-consistent FQE with patient-level bootstrap uncertainty.
  - `conservative_policy.py` & `uncertainty.py`: support-aware action constraints, explicit low-support abstention, multi-seed evaluation, simulator misspecification stress tests, and strict superiority / justified non-inferiority gate against constant-dose and observation baselines.
- **Exit Gate**: `POLICY_EVALUATION_VALIDATED` remains `LOCKED_SCIENTIFIC_FAILURE` unless a policy demonstrates non-degenerate action diversity, adequate support, low cross-seed variance, and statistically validated superiority over constant-dose baselines under pre-registered criteria.

### Stage `P6.5` — Causal & Policy Research Interface (`P6-501`–`P6-512`)
- **Deliverables**:
  - XSS-safe (`textContent` / safe DOM only, CSP-enforced) research panels for: Target-Trial Spec view, Causal DAG, Propensity Overlap histogram, Covariate Balance (Love plot / SMD), Positivity & ESS diagnostics, Tipping-point sensitivity curve, Simulator Reward Decomposition, State-Action Support heatmap, and Policy Comparison with uncertainty intervals.
  - Every result displays `ProvenanceOrigin`, `ExecutionClass`, capability-gate status, and explicit **Research Use Only — Non-Clinical** boundaries.

---

## 3. Alignment with Subsequent Roadmap Phases (Phases 7–9)
- **Phase 7 (Multiscale Biological Intelligence & Patient-State Integration)**: Connects validated molecular + categorical longitudinal layers via $p(z_t, \theta \mid E_{1:t}, M)$, keeping unvalidated pathology/mechanistic layers explicitly gated.
- **Phase 8 (Independent Validation, Unified Research Observatory & Scientific Release)**: Runs independent untouched dataset validations and integrates the 6 Observatory workspaces.
- **Phase 9 (Conditional Scientific Autonomy)**: Re-evaluates global `WS5` strictly after `WS1`–`WS4` pass independently and adversarial security/reproducibility audits clear; clinical decision-making remains permanently out of authority.
