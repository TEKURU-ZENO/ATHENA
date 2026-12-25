"""ATHENA WS1 Stage 3.1E (P3-107): H1.4 acquisition invariance of the phenotype representation.

H1.4 is deliberately a NARROWER claim than H1.1
------------------------------------------------
H1.1 asserted that stain-invariant representations would carry SURVIVAL signal across cohorts. It
failed, and the Stage 3.1B closeout established why in detail: slide preparation route does not
explain the hematoxylin shift (eta^2 = 0.008, p = 0.262) whereas tissue source site does
(eta^2 = 0.216, p = 0.026); stain normalisation itself perturbs nucleus counts by 7-10%; and 30 of
34 normalisation failures fell on DX FFPE slides.

H1.4 claims only that the phenotype representation is itself acquisition-invariant -- that slide
preparation route cannot be recovered from it, and that its composition survives colour
perturbation. It makes NO survival or outcome claim of any kind, and the registered failure
criteria forbid one. A representation can be acquisition-invariant and still carry no prognostic
information; H1.1 is the evidence that these are different questions.

Why the permutation null is a criterion and not a footnote
-----------------------------------------------------------
An AUC near 0.5 is the expected result both when a representation is genuinely invariant and when
the probe is simply too weak to detect anything. Those two cases have opposite meanings and the
same number. The permutation null distinguishes them: it asks what AUC this probe reaches on this
data when the labels are destroyed. If the observed AUC sits at or below the null's upper tail,
the absence of separation is a property of the representation rather than of the probe.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

HYPOTHESIS_ID = "H1.4"
STAGE = "3.1E-P3-107"

REGISTERED_ACQUISITION_AUC_MAX = 0.60
REGISTERED_CROSS_STAIN_MIN = 0.80
REGISTERED_NULL_MARGIN_MIN = 0.0

H1_1_HEURISTIC_BASELINE_AUC = 0.675


def run_h1_4_invariance(seed: int = 42, n_perm: int = 400) -> dict[str, Any]:
    """Evaluate the three H1.4 criteria from the H1.3 stability artifacts and a permutation null.

    Reuses the per-slide phenotype composition already computed for H1.3 rather than rescoring the
    tiles, so the two hypotheses are read from exactly the same representation.
    """
    import pandas as pd

    from .h1_1_failure_analysis import slide_preparation_map
    from .h1_2_luad_stability import COMPOSITION_KEYS, PRIMARY_STABILITY_KEY
    from .h1_3_stability import permutation_null_auc

    sp = ARTIFACTS / "h1_3_stability.json"
    if not sp.exists():
        raise FileNotFoundError("run the H1.3 stability analysis before H1.4")
    st = json.loads(sp.read_text())

    probe = st.get("acquisition_readout_probe", {})
    if probe.get("status") != "OK":
        raise RuntimeError(f"acquisition probe unavailable: {probe.get('status')}")
    auc = float(probe["cv_auc_from_h1_2_phenotype_features"])

    stain_r = st["h1_3_reliability_gate"]["cross_stain_contact_pearson_r"]

    # Rebuild the probe's feature matrix and labels to put a permutation null behind the AUC.
    feats = st.get("per_slide_composition")
    slide_ids = st.get("slide_ids")
    if feats is None or slide_ids is None:
        null = {"status": "FEATURES_NOT_PERSISTED",
                "note": ("h1_3_stability.json does not persist per-slide composition, so the "
                         "permutation null cannot be recomputed from it.")}
        margin = None
    else:
        prep = slide_preparation_map()
        y = np.array([1 if prep.get(s, {}).get("prefix") == "DX" else 0 for s in slide_ids])
        known = np.array([s in prep and prep[s].get("prefix") is not None for s in slide_ids])
        X = pd.DataFrame(feats)[COMPOSITION_KEYS].to_numpy(dtype=float)[known]
        X = np.where(np.isfinite(X), X, np.nanmedian(X[np.isfinite(X).all(axis=1)], axis=0)
                     if np.isfinite(X).all(axis=1).any() else 0.0)
        null = permutation_null_auc(X, y[known], n_perm=n_perm, seed=seed)
        margin = float(null["separation_margin"])

    c1 = bool(auc <= REGISTERED_ACQUISITION_AUC_MAX)
    c2 = bool(stain_r is not None and stain_r >= REGISTERED_CROSS_STAIN_MIN)
    c3 = bool(margin is not None and margin >= REGISTERED_NULL_MARGIN_MIN)

    gate = {
        "c1_acquisition_domain_auc": {"value": auc, "threshold": REGISTERED_ACQUISITION_AUC_MAX,
                                      "comparator": "le", "pass": c1,
                                      "h1_1_heuristic_baseline": H1_1_HEURISTIC_BASELINE_AUC},
        "c2_cross_stain_contact_pearson_r": {"value": stain_r,
                                             "threshold": REGISTERED_CROSS_STAIN_MIN,
                                             "comparator": "ge", "pass": c2},
        "c3_permutation_null_separation_margin": {"value": margin,
                                                  "threshold": REGISTERED_NULL_MARGIN_MIN,
                                                  "comparator": "ge", "pass": c3},
        "verdict": "PASSED" if (c1 and c2 and c3) else "FAILED",
    }

    report = {
        "stage": STAGE,
        "hypothesis_id": HYPOTHESIS_ID,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "claim_scope": (
            "Acquisition invariance of the phenotype representation ONLY. No survival, prognostic "
            "or outcome claim is made or implied; H1.1 failed at precisely that step and its "
            "failure is not revisited here."
        ),
        "primary_stability_metric": PRIMARY_STABILITY_KEY,
        "acquisition_probe": probe,
        "permutation_null": null,
        "cross_stain_reproducibility_source": "artifacts/h1_3_stability.json",
        "h1_4_invariance_gate": gate,
    }
    (ARTIFACTS / "h1_4_invariance.json").write_text(json.dumps(report, indent=2, default=float))
    return report
