# ATHENA Phase 3 Closeout Report

**Status**: Complete (Governance & Gate-Locked Release)  
**Baseline anchor**: `v2.4-research-freeze` (`BASELINE-V2.4`, `PASSED`)  
**WS5 Intelligence Gate**: **`BLOCKED`** (`ws5_unlocked = false`; runtime HTTP `423` / `WorkstreamGateLockedError` enforced)

---

## 1. Executive Summary

Phase 3 tested five falsifiable workstreams under strict provenance separation (six distinct `ProvenanceOrigin` classes), pre-registered acceptance thresholds, external dataset boundary checks, reciprocal supersession rules, and runtime gate locking:

- **What passed**: Longitudinal categorical transition forecasting and conformal uncertainty (`H2.3`), three-tier mechanistic schedule identifiability bounds (`H2.2`), and positivity- and sensitivity-gated counterfactual refusal (`H4.1`).
- **What failed or hit structural limits (preserved rather than tuned away)**:
  - **WS1 (`H1.1`, `H1.2`, `H1.3`)**: Cross-stain survival transfer (`C = 0.4938`) and PanNuke multi-class `mPQ` (`0.4117` in `H1.2`; `0.4112` in `H1.3` with +86% training patches) did not reach their pre-registered thresholds. `H1.4` (`REGISTERED`) remains governance-blocked because its registered prerequisite `H1.3` failed.
  - **WS3 (`H3.1`, `H3.3`)**: Protocol A baseline-hazard adaptation lowered IBS below the KM null on MSKCC (`0.0428` vs `0.0464`) and OncoSG (`0.1380` vs `0.1698`) and bounded `|log(O/E)| <= 0.1718`, but OncoSG calibration slope remained outside `[0.75, 1.25]` (`Van Houwelingen slope = 2.004`, 95% CI `[1.284, 2.976]`). `H3.2` remains blocked by WS1.
  - **WS4 (`H4.2` superseded, `H4.3` failed)**: `H4.2` numerically achieved disagreement `< 0.25` (`0.0263` at `alpha_cql = 5.0`) only by collapsing onto MTD (`mean return = 4.66` vs best constant dose `0.25` at `19.45`). Under `H4.3`'s non-degeneracy guards, **`0 / 6`** `(alpha_cql, gamma)` settings satisfied all criteria simultaneously (best RL return `14.03`, margin `-5.42`, disagreement `0.5602-0.5940`, abstention `0.5567`).
- **Governance outcome**: Because `WS1`, `WS3`, and `WS4` did not pass all active gates, `WS5` (`H5.1`) stays **locked** (`ws5_unlocked = false`), preventing downstream narrative explanation from overriding unestablished empirical evidence.

---

## 2. Workstream & Hypothesis Matrix

| Workstream | Workstream Gate | Hypothesis | Recorded Status | Gate State | Key Artifact / Measured Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline | — | `BASELINE-V2.4` | `PASSED` | `PASSED` | [`v2.4-research-freeze.json`](../artifacts/v2.4-research-freeze.json) |
| **WS1** | **`FAILED`** | `H1.1` | `FAILED` | `SUPERSEDED` (by `H1.4`) | [`h1_1_report.json`](../artifacts/h1_1_report.json) — cross-stain `C = 0.4938` (`A0`), `0.4875` (`A5`); TSS var `0.2298` |
| WS1 | `FAILED` | `H1.2` | `FAILED` | `SUPERSEDED` (by `H1.3`) | [`h1_2_report.json`](../artifacts/h1_2_report.json) — PanNuke `mPQ = 0.4117` (target `>= 0.55`), `AJI = 0.6708` |
| WS1 | `FAILED` | `H1.3` | `FAILED` | `FAILED` | [`h1_3_report.json`](../artifacts/h1_3_report.json) — locked fold3 `mPQ = 0.4112` (target `>= 0.44`); cross-stain `r = 0.9444` |
| WS1 | `FAILED` | `H1.4` | `REGISTERED` | `PENDING` (blocked) | Blocked by `PrerequisiteNotSatisfiedError` (`prerequisite_hypotheses: [H1.3]`, `H1.3` is `FAILED`) |
| **WS2** | **`PASSED`** | `H2.1` | `BLOCKED_MISSING_LONGITUDINAL_DATA` | `SUPERSEDED` (by `H2.3`) | [`longitudinal_feasibility_audit.json`](../artifacts/longitudinal_feasibility_audit.json) — GDC lacks continuous burden measurements |
| WS2 | `PASSED` | `H2.2` | `PASSED` | `PASSED` | [`h2_2_identifiability.json`](../artifacts/h2_2_identifiability.json) — `0/7` point estimates emitted (`jacobian_rank = 2`, `FIM cond = 8.22e24`) |
| WS2 | `PASSED` | `H2.3` | `PASSED` | `PASSED` | [`h2_3_longitudinal_report.json`](../artifacts/h2_3_longitudinal_report.json) — logloss ratio `0.6663`, conformal abs error `0.0032` |
| **WS3** | **`FAILED`** | `H3.1` | `FAILED` | `SUPERSEDED` (by `H3.3`) | Specification error (`H1.1` dependency) & unpowered MSKCC slope width |
| WS3 | `FAILED` | `H3.3` | `FAILED` | `FAILED` | [`h3_3_transport_report.json`](../artifacts/h3_3_transport_report.json) — IBS beats KM null, but OncoSG slope CI excludes `1.0` |
| WS3 | `FAILED` | `H3.2` | `REGISTERED` | `PENDING` (blocked) | Blocked until WS1 passes |
| **WS4** | **`FAILED`** | `H4.1` | `PASSED` | `PASSED` | [`h4_1_causal_gating_report.json`](../artifacts/h4_1_causal_gating_report.json) — `0` unblocked violations; `5/5` queries refused cleanly |
| WS4 | `FAILED` | `H4.2` | `PASSED` (`DEGENERATE`) | `SUPERSEDED` (by `H4.3`) | [`h4_2_policy_report.json`](../artifacts/h4_2_policy_report.json) — disagreement `0.0263` achieved via MTD collapse (`return = 4.66` vs `19.45`) |
| WS4 | `FAILED` | `H4.3` | `FAILED` | `FAILED` | [`h4_3_policy_report.json`](../artifacts/h4_3_policy_report.json) — `0/6` settings pass guarded stability, return margin, and abstention |
| **WS5** | **`BLOCKED`** | `H5.1` | `GATED_LOCKED` | `BLOCKED` | Blocking gates: `WS1:H1.3`, `WS1:H1.4`, `WS3:H3.2`, `WS3:H3.3`, `WS4:H4.3` |

---

## 3. Verification Snapshot

- `H1.4` prerequisite verification (`prepare_registered_run("H1.4", verify_hashes=False)`) raises `PrerequisiteNotSatisfiedError` naming `H1.3 (status FAILED)`.
- All Phase 3 negative findings are documented in companion notes:
  - [`H1_1_FAILURE_ANALYSIS.md`](H1_1_FAILURE_ANALYSIS.md)
  - [`WS3_TRANSPORTABILITY_FINDING.md`](WS3_TRANSPORTABILITY_FINDING.md)
  - [`WS4_POLICY_DEGENERACY_FINDING.md`](WS4_POLICY_DEGENERACY_FINDING.md)
  - [`PHASE2_SCIENTIFIC_CONCLUSIONS.md`](PHASE2_SCIENTIFIC_CONCLUSIONS.md)
