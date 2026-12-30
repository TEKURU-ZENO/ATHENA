# ATHENA Phase 4 — Research Charter
## Biological Intelligence, Patient-State Modelling & Evidence-Grounded Research

- **Frozen Baseline**: `v3.0-phase3-closeout` (`fa68b5b0083b4ffe2b76d922eb091f43a27718a7`)
- **Master Specification**: [`PHASE4_MASTER_BLUEPRINT.md`](PHASE4_MASTER_BLUEPRINT.md)
- **Phase 3 Record**: [`PHASE3_CLOSEOUT.md`](PHASE3_CLOSEOUT.md)

---

## 1. Mission & Scientific Identity

Phase 3 established what ATHENA's current evidence supports and what it does not. Phase 4 transitions ATHENA from running isolated predictive benchmarks on oncology cohorts to constructing an **uncertainty-aware, multi-scale biological representation of tumour state**, tracking **probabilistic patient-state evolution**, and gating every scientific claim by verified capability-specific evidence.

## 2. Five Phase 4 Workstreams

| Workstream | Core Scientific Question | Entry Baseline |
| :--- | :--- | :--- |
| **`WS-BIO`** (`P4.1`) | Can improved instance-separation and multi-task pathology architectures overcome `H1.3`'s `mPQ` (`0.4112`) and `Dead`-class (`0.073`) bottlenecks on an untouched external pathology benchmark? | `H1.1`–`H1.3` `FAILED`; `H1.4` blocked; pixel-space only |
| **`WS-LONG`** (`P4.2`) | Can covariate-conditioned, Bayesian, hidden-Markov, or semi-Markov models improve patient-disjoint longitudinal state forecasting over `H2.3`, and can a reduced 2–3 parameter ODE be paired with genuinely quantitative serial imaging/RECIST data? | `H2.3` `PASSED` (categorical); `H2.1` `BLOCKED_MISSING_LONGITUDINAL_DATA`; `H2.2` `PASSED` (`0/7` identifiable) |
| **`WS-MOL`** (`P4.3`) | Can multi-assay molecular profiles (RNA-seq, somatic mutations, CNV) and traceable pathway activity inference—with explicit 6-state missingness—yield reproducible biological representations without equating mutations with pathway activity? | 20 binary driver genes $\to$ 8 binary pathway fractions |
| **`WS-TWIN`** (`P4.4`) | Can an immutable, event-driven probabilistic twin $p(z_t, \theta \mid E_{1:t})$ fuse validated modalities, abstain when evidence is insufficient, and improve verified sequential forecasts? | Static `PatientRecord` + `PRIOR_HEURISTIC` simulator |
| **`WS-VALID`** | Can shrunk slope + baseline-hazard adaptation achieve calibrated external survival transport on a genuinely untouched LUAD cohort ($\ge 60$ events) without reusing OncoSG or MSKCC? | `H3.3` `FAILED` on OncoSG slope CI `[1.284, 2.976]` |

## 3. Three Locked Programme Decisions

1. **Preserve Phase 3 verdicts permanently.** Never alter `H1.1`–`H5.1` recorded statuses, never force `H1.4` past its failed `H1.3` prerequisite, and never conceal negative results (`H1.1`, `H1.2`, `H1.3`, `H3.1`, `H3.3`, `H4.2` degeneracy, `H4.3`).
2. **Maintain the two-longitudinal-problem boundary.** Categorical disease-response transition forecasting (`H2.3`) is an active capability (`LONGITUDINAL_STATE_FORECAST_VALIDATED`); continuous tumour-burden ODE inference (`MECHANISTIC_INFERENCE_VALIDATED`) remains `UNAVAILABLE_MISSING_DATA` until real serial burden + dosing data exists.
3. **Separate scientific failure from data unavailability—and keep global `WS5` locked.** Capability-specific evidence gates prevent deadlocking validated work while preserving the hard `WS5` lockout (`SCIENTIFIC_AUTONOMY_ENABLED = LOCKED_GLOBAL_WS5`) and rejecting any conflation of scientific intelligence with an unrestricted LLM.
