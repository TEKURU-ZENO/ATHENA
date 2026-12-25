# WS3 finding: baseline-hazard transport works; calibration-slope transport does not

**Stage** 3.3 / 3.3B (P3-108) · **Hypotheses** H3.1 (superseded), H3.3 (successor)
**Status** Criterion 1 met on both cohorts. Criterion 2 failed. WS3 gate: **FAILED**.

---

## Summary

The Phase 2.4 transportability defect is real, is now explained, and is fixed. The remaining
failure is a different one, and it is not fixable by any amount of adaptation at these cohort
sizes.

| | MSKCC-LUAD | OncoSG-LUAD |
|---|---:|---:|
| IBS, source baseline transported unchanged | 0.0717 | 0.1708 |
| IBS, baseline + slope adapted on `S_cal` | **0.0428** | **0.1380** |
| Kaplan–Meier null IBS on `S_eval` | 0.0464 | 0.1698 |
| IBS − KM null | **−0.0036** | **−0.0318** |
| Observed / expected events | 24 / 28.5 | 44 / 49.6 |
| \|log(O/E)\| | 0.1718 | 0.1188 |
| van Houwelingen slope 95% CI on `S_eval` | [0.473, 1.390] | **[1.284, 2.976]** |
| Evaluation events | 24 of 302 | 44 of 151 |

The 0.0717 figure reproduces the frozen v2.4 anchor **exactly**, which is what gives confidence
that the implementation is measuring the same thing the baseline did.

---

## 1. Why a strong C-index sat beside a terrible Brier score

v2.4 reported an MSKCC C-index of 0.7600 alongside an integrated Brier score of 0.0717 against a
KM null of 0.0474 — the model ranked patients well and predicted their survival probabilities worse
than a curve ignoring covariates entirely. That combination is diagnostic rather than paradoxical.

The C-index depends only on the **ordering** of risk scores, so it is invariant to the baseline
hazard. The Brier score depends on absolute predicted survival, `S(t|x) = exp(-H₀(t)·exp(βᵀx))`,
and `H₀` encodes the *source* cohort's event rate, follow-up intensity and censoring pattern.
Transporting `β` across cohorts is easy. Transporting `H₀` is not. MSKCC has a different event
rate, so the source `H₀` is simply the wrong baseline and every predicted probability inherits
that error.

Re-estimating `H₀` on a patient-disjoint target calibration split, with `β` held fixed, resolves
it on both cohorts. **This part worked.**

## 2. H3.1's second criterion could not have been met by any method

H3.1 required 1-year and 2-year calibration slopes within [0.75, 1.25] — a band 0.50 wide. The
bootstrap intervals on MSKCC are 1.47 to 1.85 wide, and the van Houwelingen interval is 0.92 wide.
**Every MSKCC slope interval contains 1.0**, so calibration was not rejected there; it was not
*measurable*. Twenty-four events among 302 evaluation patients cannot pin a slope across five risk
strata to ±0.25.

A criterion that no outcome could satisfy tests the cohort's size, not the method. H3.1 was
registered without a power analysis, and that is recorded as a defect in the criterion rather than
as an excuse for the result.

Two methodological corrections were needed before this conclusion could be trusted, and the first
was my own error:

- **Observed risk per bin must be Kaplan–Meier estimated.** My first implementation computed it as
  a naive proportion among patients not censored before the landmark, which discards most of a
  cohort with 24 events and inflates the apparent slope. Correcting it barely moved the point
  estimates (3.89 → 3.78 on MSKCC at 1 year), which is itself informative: the large slopes were
  not a censoring artefact.
- **The over-shrunk risk score was mine too.** I had hardcoded the ridge penalty at 2.0. Heavy
  shrinkage compresses the linear predictor, which shows up externally as a slope far above 1.
  Selecting the penalty by cross-validation *within the source cohort only* was the right fix;
  it happened to select 2.0 anyway, so shrinkage was not the cause and the slopes of 4.1–5.1 were
  genuine.

## 3. OncoSG is genuinely miscalibrated, and that is reported as such

After adapting both the slope and the baseline on `S_cal`, MSKCC's van Houwelingen slope moved from
4.15 to 0.898 — good. OncoSG's moved from 5.14 to 2.004, and its interval **[1.284, 2.976] excludes
1.0**.

The adaptation slope fitted on OncoSG's `S_cal` was 2.567, and a residual slope of 2.0 remained on
`S_eval`. With roughly 75 patients and 22 events per half, the slope estimate is not stable between
two halves of the *same cohort*. That is a real failure of slope transport, not a power artefact: a
wide interval that excludes 1.0 still rejects calibration at the 5% level, and it is reported that
way rather than explained away.

## 4. What H3.3 asks instead, and what it still does not claim

H3.3 keeps criterion 1 unchanged and replaces the unmeasurable slope criterion with two quantities
that the available event counts can actually estimate:

- **Slope CI excludes 1.0, count = 0** — a *non-rejection* criterion matched to available power. It
  can be failed by genuine miscalibration, as OncoSG fails it, but cannot be failed merely because
  a cohort is small. It does **not** establish that the slope equals 1 and must not be reported as
  though it did.
- **max \|log(observed/expected events)\| ≤ 0.2231** — calibration-in-the-large, i.e. an O/E ratio
  within roughly [0.80, 1.25]. This depends on the *total* event count rather than on counts within
  risk strata, so it stays estimable at 24 events. It passed on both cohorts, and it is the
  quantity that actually guards against a transported baseline predicting the wrong number of
  events.

**H3.3's verdict is FAILED**, on the slope non-rejection criterion, because of OncoSG.

## 5. Why no further method was tried

A shrinkage estimator for the adaptation slope — pulling `γ` toward 1 — would very likely stabilise
OncoSG. It was deliberately **not** tried.

Both external cohorts are `HISTORICAL_FROZEN_REFERENCE`. Choosing an estimator *after* seeing which
one fails, on a frozen holdout, is locked-test tuning: precisely the pattern the H1.1 closeout
exists to stop being repeated, and precisely what the audit's "no repeated use of historical
holdouts for model selection" rule forbids. Pre-registration does not launder it when the method
was selected in response to the failure.

Any such estimator belongs in a successor hypothesis registered before it is run, by someone who
has not already seen these numbers. **WS3 is recorded as failed.**

## 6. A governance gap found on the way

H3.1 declares `prerequisite_hypotheses: [H1.1]`. While preparing to run it, prerequisites were
found to be **declared throughout the registry but never enforced anywhere** — H3.1 would have run
and been recorded despite depending on a FAILED hypothesis, and H5.1 would have been checked only
by the separate WS5 lockout. Enforcement was added (`athena_registry.verify_prerequisites`), with
the rule that a superseded prerequisite is satisfied only if its successor has itself **passed**:
retiring a prerequisite must not satisfy it.

That enforcement then correctly blocked H3.1 from a formal registered run, so its analysis is
recorded without a run manifest.

The H1.1 dependency is itself a specification error. H3.1 and H3.3 fit a Cox model on clinical
covariates only — age, stage, sex, pack-years — and no imaging-derived feature appears in their
dataset boundaries. There is no path by which a stain-invariance result could alter a
baseline-hazard transport result. H3.3 drops the dependency; because dropping it also *unblocks*
the hypothesis, which benefits whoever drops it, the justification is stated explicitly in
`configs/hypotheses/H3.3.yaml` for audit. H3.2 keeps its WS1 prerequisite, because H3.2 genuinely
does consume imaging features.

## Reproducing

```
python scripts/run_h3_transport.py H3.3
```

Protocol parameters (adaptation fraction 0.5, split seed 3301) are read from the registered
hypothesis and are not arguments, so a run cannot quietly change them. `S_cal`/`S_eval`
disjointness is asserted at runtime.

## Disclosure

Criterion 1 was **already observed to pass** at these exact settings during H3.1 diagnosis, on
these same frozen cohorts. Its reading under H3.3 is therefore confirmatory and is not independent
evidence. The settings were fixed before the diagnostic runs and are unchanged, so no setting was
chosen after seeing an outcome — but the outcome was seen, and that is recorded here and in the
hypothesis file rather than left to be discovered.
