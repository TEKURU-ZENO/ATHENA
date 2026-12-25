# WS4 finding: offline-RL policy stability on the LV-PKPD simulator is obtainable only by degeneracy

**Stage** 3.4 / 3.4B (P3-111, P3-112) · **Hypotheses** H4.2 (superseded), H4.3 (successor)
**Status** Negative finding. Recorded rather than worked around.

---

## Summary

H4.2 asked for cross-seed offline-RL action disagreement below 0.25 on well-supported states,
against a Phase 2.4 anchor of 0.855. **That criterion is met.** It is met by a policy whose return
and time-to-progression are identical to maximum-tolerated dose, which this analysis shows to be
the *worst* of the five constant-dose policies on this simulator.

The criterion is therefore satisfiable without learning anything. H4.2 is superseded by H4.3, which
keeps the disagreement threshold unchanged and adds the two guards H4.2 lacks: the policy must
issue recommendations on at least half of well-supported states, and it must strictly beat the best
constant-dose policy.

Three separate defects were found along the way. Two were mine.

---

## 1. The constant-dose family was never evaluated

The Phase 2.4 RL benchmark compared CQL against **MTD** and **AT50** only. Neither is a
constant-low-dose policy, and the constant-dose family was never swept. Sweeping it on 40 held-out
simulated patients (seed 777, identical patients for every policy):

| constant dose | mean return | mean TTP (days) |
|---:|---:|---:|
| 0.00 | 11.85 | 174.3 |
| **0.25** | **19.45** | **281.8** |
| 0.50 | 8.82 | 137.6 |
| 0.75 | 6.09 | 106.0 |
| 1.00 (= MTD) | 4.67 | 94.2 |

Maximum dose is the worst policy available, by a factor of four in return. Every learned policy was
being compared against it and against AT50, so "beats the baseline" meant beating the two weakest
options on offer. A constant 0.25 dose beats every learned policy measured here.

This is the single most consequential item in this document, because it changes how the existing
v2.4 RL results should be read.

## 2. My first support measure did not measure support

H4.2's criterion is defined on *well-supported* states, so the support measure decides what the
number means. My first version estimated the behaviour action distribution from the **k nearest
neighbours** with weights `1/(1+d)`, and took the effective sample size as `sum(w)² / sum(w²)`.

With a fixed `k`, those weights are all of similar magnitude whether the neighbours are adjacent or
far away, so the ESS returns approximately `k` everywhere. Measured ESS median was 49.0 with
`k = 50`, every one of 300 evaluation states read as well-supported, the abstention rate was 0.0,
and supported-state disagreement (0.68) was indistinguishable from the all-states figure (0.71).
The quantity measured how *uniform* the weights were, not how much data was nearby.

Replacing it with a **fixed-bandwidth** Gaussian kernel over the whole reference set, with the
bandwidth set from the median nearest-neighbour distance of the behaviour states, fixed this: ESS
median fell to 2.21, 106 of 300 states remained supported, and the abstention rate rose to 0.647.
`tests/scientific/test_causal_and_transport.py::test_support_ess_falls_off_with_distance` pins the
corrected behaviour so it cannot regress.

**Support masking alone did not rescue stability.** Supported-state disagreement was 0.604 against
0.707 for all states. Positivity is not the main driver of cross-seed instability here, which is
itself worth knowing, since it is the mechanism H4.2's statement proposes.

## 3. Conservatism buys stability by giving up

Sweeping the CQL conservatism coefficient (five seeds, 106 supported states of 300):

| `alpha_cql` | distinct actions used | supported disagreement | mean return | mean TTP |
|---:|---:|---:|---:|---:|
| 1.0 | 5 | 0.736 | 10.50 | 165.7 |
| 5.0 | 2 | **0.028** | 4.67 | 94.2 |
| 20.0 | 2 | **0.000** | 4.67 | 94.2 |

At `alpha_cql >= 5` the policy selects maximum dose on 98 of 106 supported states. Its return and
TTP match the MTD baseline to three significant figures. Every seed agrees because every seed has
converged on the same degenerate behaviour, so the disagreement rate reports convergence and says
nothing about whether the policy is right.

The trade-off is strict in both directions: **stability XOR non-triviality**. The best non-trivial
setting (`alpha_cql = 1`) reaches 54% of the return of a constant 0.25 dose while disagreeing with
itself across seeds on 74% of supported states.

## 4. A plausible mechanism, tested and refuted

Per-step reward is nearly action-invariant — 0.748, 0.850, 0.869, 0.827, 0.799 by increasing dose —
so almost all of the value difference between policies lives in **episode length**, not in per-step
reward. A discount factor of 0.97 per 14-day cycle values a year of additional survival at
`0.97²⁶ ≈ 0.45`, which works directly against the clinical objective of delaying progression. This
was a plausible explanation for the agent's preference for high doses.

Raising the discount to 0.995 changed return from 10.50 to **10.49** and supported disagreement
from 0.736 to **0.764**. The hypothesis is refuted and is recorded as refuted rather than quietly
dropped.

---

## What H4.3 requires instead

All three criteria must hold **at the same hyperparameter setting**; satisfying them at different
settings is not a pass.

1. `cross_seed_supported_action_disagreement < 0.25` — unchanged from H4.2 and from v2.4, same
   definition (`mean(ptp(actions) > 0)` across five seeds).
2. `mean_return_minus_best_constant_dose > 0` — strictly beats the best constant-dose policy on the
   same held-out patients. This is the guard against collapse: a policy that stabilises by
   reverting to a fixed dose cannot exceed the best fixed dose.
3. `supported_state_abstention_rate <= 0.5` — abstention is correct on *unsupported* states, but a
   policy abstaining on most *supported* states would drive disagreement towards zero without
   deciding anything, reproducing the degeneracy by another route.

H4.3's registered failure criteria require a negative finding to be published if no setting
satisfies all three, and explicitly forbid reverting to the MTD-only comparison or reporting the
criteria from different settings as though they held together.

## Reproducing

```
python scripts/run_h4_causal.py H4.2    # records the degenerate-stability finding
python scripts/run_h4_causal.py H4.3    # evaluates the guarded criteria
```

Both require WS2 to have passed, which the prerequisite check enforces.

## Scope

Every number here is from the LV-PKPD simulator (`SYNTHETIC_SIMULATOR`), whose boundary permits
hyperparameter tuning. Nothing in this document is a clinical finding, and none of it transfers to
patient dosing. The claim is about what this benchmark can and cannot establish about offline RL
on this simulator — specifically, that its reported disagreement figures must be read alongside a
constant-dose comparison or they mean very little.
