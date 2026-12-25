# ATHENA — Phase 3 Scientifically Governed Research Platform

**ATHENA** (*Adaptive Therapeutic & Health Intelligence through Evidence, Neurobiology and Autonomous Reasoning*) is a computational oncology research platform built on strictly audited **real external LUAD cohorts** paired with an explicitly labeled **mechanistic simulator & simulator-trained RL sandbox**.

---

## Current Phase 3 Status

Phase 3.0 added the scientific governance layer: six provenance origins, a declarative
hypothesis registry (`configs/hypotheses/H1.1.yaml` … `H5.1.yaml`), dataset-role boundary
enforcement with SHA-256 verification, versioned run manifests, and a runtime WS5 lockout.
**No hypothesis status in this repository is set by hand to a convenient value** — each is the
recorded outcome of a single locked evaluation, and negative results stay negative.

Three of the five workstreams now have recorded outcomes, and two of those are failures. They are
reported as failures. **WS5 remains locked, and that is the system working rather than a defect to
route around**: a scientific-intelligence layer that narrated conclusions on top of evidence which
did not hold would be worse than none.

| Hypothesis | Stage | Status | Outcome of record |
| :--- | :--- | :--- | :--- |
| **H1.1** Stain-invariant survival transfer | 3.1B | **`FAILED`** · superseded by H1.4 | Cross-stain C `0.4938` vs `0.60`; TSS stain variance `0.2298` vs `≤0.10`. Diagnosed closeout — see below. |
| **H1.2** Multi-class cell phenotypes | 3.1C | **`FAILED`** · superseded by H1.3 | Locked fold3 mPQ `0.4117` vs `0.55`; cross-tile r `0.4377` vs `0.85`. Cross-stain r `0.9128` passes and bPQ `0.6287` beats the v2.4 baseline `0.4956` by 26.9%. |
| **H1.3** SOTA-anchored phenotyping | 3.1D | `REGISTERED` | Successor to H1.2: published 2-fold protocol, mPQ threshold `0.44` as a 5% non-inferiority margin below HoVer-Net's `0.4629`, reliability by ICC(2,k) on 24 tiles/slide. |
| **H1.4** Acquisition invariance | 3.1E | `REGISTERED` | Successor to H1.1, deliberately narrower: invariance of the representation itself, with **no** survival claim. |
| **H2.1** Mechanistic ODE calibration | 3.2 | `BLOCKED_MISSING_LONGITUDINAL_DATA` · superseded by H2.3 | Permanently unanswerable: no ATHENA-accessible cohort records continuous tumour burden. |
| **H2.2** Three-level identifiability | 3.2 | `REGISTERED` | Structural / practical / posterior partitions; bounds what any mechanistic WS2 study could recover on a real surveillance schedule. |
| **H2.3** Multi-state response transitions | 3.2B | **`PASSED`** | Held-out log-loss ratio `0.6663` vs persistence; conformal coverage error `0.0032`; zero unidentifiable rates emitted as point estimates. See below. |
| **H3.1** Baseline-hazard transport | 3.3 | **`FAILED`** · superseded by H3.3 | IBS criterion met; slope criterion **not estimable** as registered (±0.25 demanded from 24 events). |
| **H3.3** Power-matched transport | 3.3B | **`FAILED`** | IBS below KM null on both cohorts and calibration-in-the-large passed, but OncoSG's slope CI `[1.284, 2.976]` excludes 1.0. See below. |
| **H3.2** Multimodal gain | 3.3 | `REGISTERED` | Blocked by its WS1 prerequisite, which is genuine — it consumes imaging features. |
| **H4.1** Positivity-gated counterfactuals | 3.4 | `REGISTERED` | Overlap + marginal sensitivity Γ\* computed before any effect is issued; refusal is a first-class result. |
| **H4.2** Policy stability | 3.4 | `REGISTERED` · superseded by H4.3 | Criterion is satisfiable **by degeneracy** — see below. |
| **H4.3** Non-degenerate policy stability | 3.4B | `REGISTERED` | Adds the guards H4.2 lacks: must beat the best constant-dose policy and must actually issue recommendations. |
| **H5.1** Scientific intelligence | 3.5 | `GATED_LOCKED` | Implemented and tested; runtime lockout engaged because WS1–WS4 do not all pass. |

### Two governance gaps were found and closed

**Supersession.** Once H1.1 and H1.2 failed, WS5 was unreachable *by construction* — the gate
requires every WS1–WS4 hypothesis to pass, and a failed status is permanent. A failed hypothesis
now keeps its status and every recorded metric, while a reciprocally-declared successor in the
same workstream carries the gate and must pass its own pre-registered criteria. Supersession
cannot launder a failure into a pass, and `tests/registry/test_supersession.py` pins that.

**Prerequisites were declared but never enforced.** `prerequisite_hypotheses` and
`prerequisite_workstreams` appeared throughout the registry and were checked nowhere, so a
hypothesis could run and be recorded before the work it depends on had passed. Enforcement was
added, with the rule that a superseded prerequisite is satisfied **only** if its successor has
itself passed — retiring a prerequisite must not satisfy it. This immediately and correctly
blocked H3.1, H3.2, H4.1 and H4.2.

### WS2: the answerable form of the mechanistic question (H2.3 `PASSED`)

H2.1 asked for calibration of a continuous tumour-burden ODE. The GDC follow-up records contain no
continuous burden at all — no RECIST diameters, no volumes, no lesion counts — so H2.1 is
permanently unanswerable and stays blocked. The same records do carry real longitudinal structure
of a different kind: 363 patients with repeated, dated, observed response states and 160
progression events across TCGA-LUAD and CPTAC-3.

H2.3 fits a continuous-time Markov chain over those observed response categories — 330
trajectories, 670 transition pairs, patient-disjoint split fixed by seed before fitting. The claim
is correspondingly weaker than H2.1's and is stated that way throughout: transitions between
observed response categories, **not** growth-kinetic parameters.

Fitting an unidentifiable transition to zero was my own modelling error rather than a property of
the data: structurally zeroing unidentifiable rates gave held-out states probability ≈ 1e-12 and
a log-loss ratio of 1.3186, losing to persistence. Separating *fittable* transitions (all
clinically possible ones, freely estimated) from *identifiable* ones (a reporting decision) and
adding a weakly informative log-normal prior moved it to **0.6663**. Six of sixteen rates are
reported with intervals; ten are refused as unidentified.

### WS3: baseline-hazard transport works, slope transport does not (`FAILED`)

Full write-up: **`docs/WS3_TRANSPORTABILITY_FINDING.md`**.

The v2.4 puzzle — MSKCC C-index `0.7600` beside an IBS of `0.0717` against a KM null of `0.0474` —
is diagnostic rather than paradoxical. The C-index depends only on the *ordering* of risk scores
and is invariant to the baseline hazard; the Brier score depends on absolute survival
`exp(-H₀(t)·exp(βᵀx))`, and `H₀` encodes the source cohort's event rate. Transporting `β` is easy;
transporting `H₀` is not.

Re-estimating `H₀` on a patient-disjoint `S_cal` with `β` held fixed reproduced the `0.0717` anchor
**exactly** and reduced it to `0.0428` on MSKCC (KM null `0.0464`) and `0.1380` on OncoSG (KM null
`0.1698`). Calibration-in-the-large passed on both. **That part worked.**

What failed is slope transport, and the reasons differ by cohort. On MSKCC every slope interval
*contains* 1.0 but is 0.92–1.85 wide against a band only 0.50 wide: calibration was not rejected,
it was not **measurable** from 24 events. On OncoSG the interval `[1.284, 2.976]` *excludes* 1.0 —
genuine residual miscalibration, reported as such rather than explained away as low power.

A shrinkage estimator for the adaptation slope would very likely fix OncoSG and was deliberately
**not** tried. Choosing a method after seeing which one fails, on a `HISTORICAL_FROZEN_REFERENCE`
split, is exactly the locked-test tuning the H1.1 closeout exists to stop repeating.

### WS4: policy stability is obtainable only by giving up

Full write-up: **`docs/WS4_POLICY_DEGENERACY_FINDING.md`**.

H4.2's disagreement criterion is met — and met by a worthless policy. At `alpha_cql ≥ 5`
cross-seed disagreement falls to `0.028`, but the policy selects maximum dose on 98 of 106
supported states, with return and TTP identical to MTD.

The constant-dose family had **never been evaluated** in the v2.4 benchmark, which compared CQL
against MTD and AT50 only:

| constant dose | mean return | mean TTP (days) |
|---:|---:|---:|
| 0.25 | **19.45** | 281.8 |
| 1.00 (= MTD) | 4.67 | 94.2 |

MTD is the *worst* constant policy, and no learned policy beats a constant 0.25 dose. The
trade-off is strict: **stability XOR non-triviality**. Two of the three defects found here were
mine — a support measure that returned ESS ≈ k everywhere and so never triggered abstention, and a
plausible discount-factor explanation that testing refuted (`10.50 → 10.49`).

### H1.1 was closed out as a diagnosed failure, not just a failed number

`docs/H1_1_FAILURE_ANALYSIS.md` (artifact: `artifacts/h1_1_failure_analysis.json`) reports six
diagnostics over the Stage 3.1B outputs. Five do not use the survival label, because with 27 test
patients and 8 events the label-dependent ones have almost no power. The headline corrections:

* **The light/dark split is a tissue-source-site axis, not a preparation axis.** Site explains
  `η² = 0.216` of hematoxylin variance (p = 0.026); FFPE-vs-frozen preparation explains
  `η² = 0.008` (p = 0.26). Calling the comparison a *stain* transfer experiment overstates what
  was varied.
* **The Phase 2 morphology features encode acquisition.** Slide preparation is recoverable from
  nuclear shape and graph statistics alone at **AUC 0.675** vs a 0.499 permutation null
  (p = 0.005), with `hematoxylin_mean` excluded to keep the probe non-circular. Colour
  normalization cannot reach that channel, which is why A1/A2 did not help.
* **Normalization is not a colour-only intervention.** Macenko shifts nucleus count by **10.0%**
  (p = 2.5e-13) and median area by 6.9%; Vahadane by 7.9% / 6.9%. The A0-vs-A1/A2 deltas
  therefore confound colour with segmentation behaviour.
* **The reported degradation is inside partition noise.** Re-splitting the same 141 patients at
  random 200 times gives C-index mean 0.530, sd 0.066, 5–95% `[0.416, 0.636]`. The observed
  0.450 sits at the **11th percentile** — low, but not distinguishable from sampling variability.
* Normalization failures are differentially selective: **30 of 34** land on DX FFPE slides, which
  are only 48% of the cohort.
* Pathologist-annotated tissue composition does **not** differ across the split (all p ≥ 0.12),
  so the two halves are not biologically different.

**Decision of record: no replacement stain hypothesis is registered.** The binding constraint is
representation quality and cohort size, not colour handling. The next WS1 milestone is H1.2.

### H1.2 replaces heuristic shape classes with annotated phenotypes

Phase 2's `small_round / large / elongated / other` were morphological descriptors, never
validated cell identities. H1.2 trains a multi-head U-Net (ImageNet-pretrained ResNet-34 encoder;
segmentation + normalized-distance + 5-class heads, marker-controlled watershed) on
**RationAI/PanNuke**, with strict fold roles: fold1 trains, fold2 selects, **fold3 is read once**.

#### Locked fold3 result (one evaluation, `artifacts/h1_2_report.json`)

| Metric | Value | Reference |
| :--- | ---: | :--- |
| **mPQ (patch-first) — PRIMARY** | **0.4117** | registered threshold `0.55` → **FAILED**; HoVer-Net published `0.4629` |
| mPQ (class-first) | 0.3394 | weights rare classes equally; Dead defined in only 199 / 2,722 patches |
| bPQ | 0.6287 | v2.4 MoNuSeg U-Net baseline `0.4956` → **+26.9%**; HoVer-Net `0.6596` |
| mean AJI | 0.6708 | — |
| multi-class detection F1 | 0.6472 | detected at IoU > 0.5 **and** typed correctly |
| phenotype accuracy on matched instances | 0.8297 | — |
| calibration ECE | 0.0392 | — |

Per-class PQ: Neoplastic `0.4876`, Epithelial `0.4217`, Inflammatory `0.3606`, Connective
`0.3548`, **Dead `0.0722`**. Per-class classification F1 on matched instances is markedly
better than PQ (Neoplastic `0.889`, Epithelial `0.867`, Inflammatory `0.783`, Connective
`0.759`, Dead `0.551`), which locates the shortfall in **instance delineation of rare and
small objects, not in phenotype assignment**. Dead nuclei are the binding constraint: 582
matched instances across the whole fold, recall `0.790` but precision `0.423`.

**How to read the FAIL.** H1.2 did not fail because the model is weak. It reached **88.9% of
HoVer-Net's published mPQ** and beat ATHENA's own prior segmentation baseline by 26.9%, while
the registered threshold `0.55` was set roughly 19% *above* the best published result on this
benchmark. The honest conclusion is that **the threshold was mis-registered, not that
multi-class phenotyping is unachievable** — and under Phase 3 rules the threshold cannot be
moved after seeing the result, so the FAIL stands as recorded. Any successor hypothesis must
register its threshold against published SOTA *before* training.

#### Second registered criterion: tile/stain reproducibility on TCGA-LUAD (n = 169 slides)

`composite_contact_tile_pearson_r ≥ 0.85` (cross-stain `≥ 0.80`), measured on 1,014 pixel-space
tiles with no nuclear ground truth — these are *reproducibility* measurements, not accuracy.

| Axis | r | Registered | Verdict |
| :--- | ---: | :--- | :--- |
| Cross-tile (3 tiles vs 3 tiles, same slide) | **0.4377** | `≥ 0.85` | **FAILED** |
| Cross-stain (colour-perturbed same tiles) | **0.9128** | `≥ 0.80` | **PASSED** |

**This split is the most informative result in Stage 3.1C.** Phenotype composition is highly
stable under colour perturbation but *unstable under which tiles you sample from the slide*.
The v2.4 heuristic baseline scored `0.8572` cross-tile on the analogous 3-tile contact feature —
so the new, biologically meaningful metric is markedly **less** tile-reproducible than the crude
shape-based one it replaces. That is not a regression in the model; the heuristic feature was
smooth across regions because it measured gross size distribution, whereas neoplastic–immune
contact is a genuinely *local* spatial property. The honest reading: **three tiles do not
characterise a slide for local spatial features**, and any downstream spatial-graph hypothesis
must either sample far more tiles or model intra-slide heterogeneity explicitly rather than
averaging it away.

Two further findings:

* **The acquisition leak identified in the H1.1 closeout is largely gone.** Slide preparation is
  recoverable from the new phenotype descriptors at **AUC 0.521**, against `0.675` for the Phase 2
  morphology features — essentially chance. The learned phenotype representation does not encode
  preparation the way hand-built shape statistics did. This directly addresses the mechanism
  diagnosed in H1.1, and is a real gain even though the hypothesis failed its thresholds.
* **Do not trust the `frac_dead` reproducibility figure.** It reports r = `0.913`, the highest of
  any descriptor, but with a mean absolute difference of `0.091` — large for a fraction — from a
  class whose locked-test PQ is `0.072` and precision `0.423`. A poorly accurate class that is
  wrong the *same way* on both tile halves yields high reproducibility. This measures
  **reproducible bias, not reproducible biology**, and is recorded as such rather than quoted as
  a strength.

Governance properties worth noting, several of which exist because a code review caught them:

* The primary metric (**patch-first mPQ**, the published PanNuke ordering) is fixed in code
  *before* fold3 is read, so the reported metric cannot be chosen after seeing which one clears
  the bar. A class-first mPQ is reported alongside it, since the two differ sharply when a class
  is rare — Dead is GT-present in only ~3.6% of fold3 patches.
* The locked run verifies the checkpoint's SHA-256 and epoch against the frozen config before
  reading a single fold3 pixel, and refuses to re-run once a result exists.
* **Lung is under 2% of PanNuke** (80 / 53 / 51 patches across folds). Lung metrics are reported
  as a *diagnostic only*, never as a registered criterion, and Epithelial has zero ground-truth
  instances in every lung patch of folds 2 and 3.
* ImageNet pretraining is registered as a `PRETRAINING_EXTERNAL` dataset boundary with the
  weights enum and torchvision version pinned, because it is an external data origin feeding
  every reported number.
* MPP remains **uncalibrated**: all spatial quantities are pixel-space and no micron claim is made.

```powershell
# H1.1 closeout diagnostics (reads existing artifacts; does not re-open the locked test)
python scripts/run_h1_1_failure_analysis.py

# H1.2, in order. Each stage refuses to run out of sequence.
python scripts/run_h1_2_experiment.py --stage cache
python scripts/run_h1_2_experiment.py --stage train
python scripts/run_h1_2_experiment.py --stage freeze
python scripts/run_h1_2_experiment.py --stage test
python scripts/run_h1_2_experiment.py --stage stability
python scripts/run_h1_2_experiment.py --stage cards
```

---

## Phase 2 Foundation (history)

The Phase 2 record below remains accurate for the layers it describes and is retained unchanged.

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
