"""Tests for the WS1 reliability statistics introduced for H1.3 and H1.4.

ICC(2,k) replaced H1.2's split-half correlation, and the permutation null was added so that an
AUC near chance can be distinguished from an uninformative probe. Both need to be shown to respond
to the thing they claim to measure, not merely to return a number.
"""

from __future__ import annotations

import numpy as np
import pytest

from athena_vision.h1_3_stability import (
    ICC_THRESHOLD,
    icc_2k,
    permutation_null_auc,
    summarise_h1_3_reliability,
)


def _slides(n_slides: int, k: int, between_sd: float, within_sd: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [rng.normal(mu, within_sd, k).tolist()
            for mu in rng.normal(0.0, between_sd, n_slides)]


def test_icc_high_when_between_slide_variance_dominates():
    r = icc_2k(_slides(100, 24, between_sd=1.0, within_sd=0.2))
    assert r["icc_2k"] > 0.95


def test_icc_low_when_within_slide_noise_dominates():
    r = icc_2k(_slides(100, 24, between_sd=0.1, within_sd=1.0))
    assert r["icc_2k"] < 0.5
    assert r["icc_21_single_tile"] < r["icc_2k"]


def test_icc_of_mean_exceeds_icc_of_single_tile():
    """Averaging k tiles must be at least as reliable as one tile; this is the whole point."""
    r = icc_2k(_slides(60, 12, between_sd=0.6, within_sd=0.8, seed=3))
    assert r["icc_2k"] >= r["icc_21_single_tile"]


def test_icc_agrees_with_spearman_brown_projection():
    """Two independent derivations of the same quantity must agree."""
    for seed in (1, 2, 3):
        r = icc_2k(_slides(80, 24, between_sd=0.7, within_sd=0.5, seed=seed))
        assert r["icc_2k"] == pytest.approx(r["spearman_brown_check"], abs=0.02)


def test_icc_reports_achieved_k_not_a_hoped_for_k():
    r = icc_2k(_slides(40, 24, between_sd=1.0, within_sd=0.3))
    assert r["k_harmonic_mean"] == pytest.approx(24.0)


def test_icc_handles_unbalanced_tile_counts():
    rng = np.random.default_rng(9)
    rows = [rng.normal(mu, 0.3, k).tolist()
            for mu, k in zip(rng.normal(0, 1.0, 50), rng.integers(4, 25, 50))]
    r = icc_2k(rows)
    assert r["icc_2k"] is not None
    assert 4.0 <= r["k_harmonic_mean"] <= 25.0


def test_icc_refuses_with_too_few_slides():
    r = icc_2k([[1.0, 2.0], [3.0, 4.0]])
    assert r["icc_2k"] is None
    assert "slides" in r["reason"]


def test_icc_is_not_inflated_by_more_tiles_alone():
    """More tiles must not rescue a measure with no between-slide signal at all."""
    r = icc_2k(_slides(80, 24, between_sd=0.01, within_sd=1.0, seed=11))
    assert r["icc_2k"] < ICC_THRESHOLD


def test_permutation_null_margin_non_negative_for_noise():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 5))
    y = rng.integers(0, 2, 120)
    p = permutation_null_auc(X, y, n_perm=60)
    assert p["separation_margin"] >= 0.0
    assert p["p_value"] > 0.05


def test_permutation_null_margin_negative_for_real_separation():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(120, 5))
    y = rng.integers(0, 2, 120)
    X[y == 1, 0] += 2.5
    p = permutation_null_auc(X, y, n_perm=60)
    assert p["separation_margin"] < 0.0
    assert p["p_value"] < 0.05


def test_permutation_null_folds_auc_around_chance():
    """A probe separating in reverse is still separating, so AUC must be folded above 0.5."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 3))
    y = rng.integers(0, 2, 120)
    X[y == 1, 0] -= 3.0
    p = permutation_null_auc(X, y, n_perm=40)
    assert p["observed_auc"] >= 0.5


def test_h1_3_gate_requires_both_criteria():
    good = {f"s{i}": v for i, v in enumerate(_slides(80, 24, 1.0, 0.2))}
    g = summarise_h1_3_reliability(good, cross_stain_r=0.91)["gate"]
    assert g["icc_passes"] and g["cross_stain_passes"]
    g2 = summarise_h1_3_reliability(good, cross_stain_r=0.60)["gate"]
    assert g2["icc_passes"] and not g2["cross_stain_passes"]


def test_h1_3_gate_reports_h1_2_contrast():
    g = summarise_h1_3_reliability({f"s{i}": v for i, v in enumerate(_slides(50, 24, 1.0, 0.3))},
                                   cross_stain_r=0.9)["gate"]
    assert g["h1_2_split_half_r_for_contrast"] == pytest.approx(0.4377)
