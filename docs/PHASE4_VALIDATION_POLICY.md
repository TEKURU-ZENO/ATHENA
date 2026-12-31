# ATHENA Phase 4 — Scientific Validation Policy

- **Master Specification**: [`PHASE4_MASTER_BLUEPRINT.md`](PHASE4_MASTER_BLUEPRINT.md)
- **Enforcement**: `athena_registry.verify_phase4_preregistration()` & `verify_dataset_boundaries()`

---

## 1. Mandatory Pre-Registration Fields (Phase 4+)

Every Phase 4+ hypothesis YAML (`programme_phase >= 4` or `P4-*`) is blocked from execution (`Phase4RegistrationError`) unless it explicitly specifies:
1. `builds_on`: prior Phase 3 / Phase 4 hypotheses and artifacts being extended or remediated.
2. `uses_new_dataset`: explicit boolean declaring whether an untouched external dataset is introduced.
3. `consumed_splits_acknowledged`: explicit list of historical splits acknowledged as retired from selection/testing.
4. `power_or_precision_justification`: quantitative sample-size, event-count, or slide-count justification proving that the registered acceptance threshold is statistically estimable (preventing unpowered criteria such as `H3.1` on 24 MSKCC events).
5. `locked_evaluation_protocol`: exact frozen checkpoint/configuration lock, single-read test rule, and patient/slide split isolation.
6. `failure_interpretation`: pre-committed scientific meaning of a negative verdict and the capability gate state that remains locked if the test fails.

## 2. Core Statistical Safeguards

- **Patient/Slide-Level Uncertainty**: Report paired bootstrap 95% CIs and two-sided $p$-values at the patient or slide level—never pseudo-replicated tile-level significance.
- **No Threshold Loosening or Post-Hoc Selection**: Once a locked test split is read, no method or hyperparameter may be changed in response to that read on the same split.
- **Explicit Distinction of Failure Modes**:
  - `SCIENTIFIC_FAILURE`: valid test ran and failed pre-registered thresholds.
  - `DATA_UNAVAILABILITY`: required measurements do not exist in admissible cohorts.
  - `PARTIAL_SCOPE_ONLY`: narrower safety/refusal check passed while primary estimation remains unproven.
- **Continuous Integration**: All governance, leakage, boundary, and scientific unit tests run automatically in GitHub Actions (`.github/workflows/ci.yml`).
