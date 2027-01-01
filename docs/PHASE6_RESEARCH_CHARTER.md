# ATHENA Phase 6 Research Charter (`P6-001`)
## Causal Inference, Treatment Dynamics & Policy Research

- **Programme Status**: Planned (`P6.0` ready to start immediately following Phase 5.1/5.2 hardening freeze)
- **Baseline Anchor**: `v5.1-phase5-hardened` (preserving `v2.4-research-freeze`, `v3.0-phase3-closeout`, `v4.0-phase4-closeout`, `v5.0-phase5-closeout`)
- **Mission**: *Build a rigorous, assumption-explicit research framework for estimating treatment-related outcomes from observational clinical evidence, modelling time-varying confounding, and redesigning/evaluating adaptive intervention policies without simulator degeneracy.*

> [!IMPORTANT]
> **Permanent Research Boundaries for Phase 6**
> 1. **Research Use Only**: No clinical treatment recommendations, patient-specific prescribing, or automated clinical dosing execution.
> 2. **No Predictive-to-Causal Conflation**: Predictive accuracy (e.g., C-index or IBS) never constitutes causal effect identification.
> 3. **Global WS5 Lock Preserved**: `SCIENTIFIC_AUTONOMY_ENABLED` remains `LOCKED_GLOBAL_WS5` (`HTTP 423` on `/api/v1/intelligence/synthesize`) throughout Phase 6.
> 4. **Capability Gate Separation**: Introduce `CAUSAL_ESTIMATION_RESEARCH_READY` (for pre-registered target-trial audits) distinct from `CAUSAL_ESTIMATION_VALIDATED` (`PARTIAL_REFUSAL_ONLY`) and `POLICY_EVALUATION_VALIDATED` (`LOCKED_SCIENTIFIC_FAILURE`).
> 5. **Historical Negative Results Preserved Forever**: Phase 3 `H4.2`/`H4.3` MTD collapse and Phase 5 `P5-H5.1` simulator reward findings stay permanently in `ScientificMemoryStore`.

---

## 1. Central Scientific Questions
1. **Observational Causal Identifiability (`P6.0`–`P6.2`)**: Under explicit target-trial emulation (time-zero alignment, new-user eligibility, positivity trimming, competing risks, and unmeasured-confounding sensitivity $\Gamma$), which LUAD treatment comparisons are empirically identifiable versus structurally unidentifiable in available cohorts?
2. **Longitudinal Time-Varying Confounding (`P6.2`)**: When treatment, disease response, toxicity, and censoring evolve sequentially, do stabilized marginal structural models (MSMs) and doubly robust sequential estimators recover known ground truth in synthetic benchmarks and explicitly refuse unsupported real observational regimes?
3. **Mechanistic Simulator & Reward Validity (`P6.3`)**: Why did `CONST_0.25` (mean return `18.0`, TTP `262.73d`) dominate `MTD` (`4.29`, `86.33d`) and `AT50` (`3.75`, `69.07d`) in Phase 5's `P5-H5.1` audit, and how must action semantics, toxicity/efficacy decomposition, and behaviour-policy support be specified independently before policy learning resumes?
4. **Support-Aware Offline Policy Evaluation (`P6.4`)**: Can support-constrained policies evaluated via IS/WIS, doubly robust OPE, and consistent finite-horizon FQE achieve non-degenerate, reproducible gains (with explicit low-support abstention) over constant-dose and observation baselines across random seeds and simulator misspecification?

---

## 2. Core Pre-Registered Estimands (`P6.0`)
- **ATE** (Average Treatment Effect) — only where positivity ($0.10 \le \hat{e}(x) \le 0.90$) and covariate balance ($\text{SMD} < 0.10$) hold.
- **ATT** (Average Treatment Effect among the Treated).
- **Horizon Risk Difference / Risk Ratio** at fixed follow-up horizons ($1, 2, 3$ years) accounting for competing risks.
- **Restricted Mean Survival Time (RMST) Difference** ($\Delta\text{RMST}(\tau)$) under IPCW censoring adjustment.
- **Dynamic Treatment Regime (DTR) Value** — strictly gated by sequential positivity and effective sample size ($\text{ESS}$).

### Mandatory Prohibited Causal Interpretations
- Never infer causal treatment efficacy when immortal-time bias, prevalent-user bias, positivity violations, or unmeasured-confounding tipping point $\Gamma \le 1.25$ are detected.
- Never extrapolate simulator-trained policies (`SIMULATOR_TRAINED`) into clinical patient recommendations.

---

## 3. Parallel External Data Acquisition Workflow
Controlled-access datasets required to unblock downstream scientific capabilities follow a formal acquisition tracker (verifying actual data dictionaries before committing):
1. **Serial Quantitative RECIST + Dosing (`MECHANISTIC_INFERENCE_VALIDATED`)**: Project Data Sphere, Vivli, YODA Project, AACR GENIE BPC NSCLC (see `docs/PHASE5_DATA_ACCESS_PROTOCOL.md`).
2. **Independent Lung-Only Pathology & Native SVS MPP (`PATHOLOGY_PHENOTYPING_VALIDATED`, `SPATIAL_REPRESENTATION_VALIDATED`)**: Non-consumed lung-only nuclear/compartment benchmark + verifiable native SVS MPP headers.
3. **Adequately Powered Independent External LUAD Cohort ($\ge 60$ `S_eval` events)**: For confirmatory replication beyond `UNTOUCHED-LUAD-EXTERNAL-2023` and underpowered `CBIOPORTAL_LUNG_NCI_2022`.
4. **Longitudinal Treatment & Confounder Cohort (`WS4` Causal)**: Cohorts with dated regimen start/stop timestamps, baseline performance status/stage, and serial response/toxicity covariates.
