"""Stage 3.1B closeout (P3-102I): H1.1 must stay FAILED and its locked result must stay intact.

The point of the governance layer is that a negative result cannot be quietly revised into a
positive one later. These tests make that mechanical.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from athena_registry import get_hypothesis

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
DOCS = ROOT / "docs"


def test_h1_1_remains_failed() -> None:
    spec = get_hypothesis("H1.1")
    assert spec.status == "FAILED", "H1.1 was closed out as FAILED and must not be revised"


def test_h1_1_acceptance_criteria_unchanged() -> None:
    """The thresholds the experiment was judged against must not drift after the fact."""
    spec = get_hypothesis("H1.1")
    by_metric = {c.metric_name: c for c in spec.acceptance_criteria}
    assert by_metric["cross_stain_c_index"].threshold == pytest.approx(0.60)
    assert by_metric["tss_stain_variance_fraction"].threshold == pytest.approx(0.10)


def test_h1_1_locked_result_preserved() -> None:
    rep = json.loads((ARTIFACTS / "h1_1_report.json").read_text())
    gate = rep["h1_1_acceptance_gate_evaluation"]
    assert gate["verdict"] == "FAILED"
    assert gate["selected_arm_mean_cross_stain_c"] == pytest.approx(0.4938, abs=1e-4)
    assert gate["mean_tss_variance_fraction"] == pytest.approx(0.2298, abs=1e-4)


def test_failure_analysis_artifacts_exist() -> None:
    assert (DOCS / "H1_1_FAILURE_ANALYSIS.md").exists()
    assert (ARTIFACTS / "h1_1_failure_analysis.json").exists()


def test_failure_analysis_did_not_reopen_the_locked_test() -> None:
    fa = json.loads((ARTIFACTS / "h1_1_failure_analysis.json").read_text())
    assert fa["locked_test_reopened"] is False
    assert fa["hypothesis_status"].startswith("FAILED")


def test_failure_analysis_covers_all_six_diagnostics() -> None:
    fa = json.loads((ARTIFACTS / "h1_1_failure_analysis.json").read_text())
    for key in ("D1_confounding_structure", "D2_domain_predictability", "D3_stage_structure",
                "D4_normalization_perturbation", "D5_normalization_failures",
                "D6_partition_stability"):
        assert key in fa, f"missing diagnostic {key}"


def test_split_is_a_site_axis_not_a_preparation_axis() -> None:
    """The central correction to the scientific record; regressing it would mislead readers."""
    fa = json.loads((ARTIFACTS / "h1_1_failure_analysis.json").read_text())
    d1 = fa["D1_confounding_structure"]
    prep_eta = d1["hematoxylin_by_preparation"]["eta_squared"]
    site_eta = d1["hematoxylin_by_tss"]["eta_squared"]
    assert site_eta > prep_eta * 5, (
        f"site eta^2 {site_eta:.4f} should dominate preparation eta^2 {prep_eta:.4f}"
    )


def test_morphology_features_encode_acquisition() -> None:
    """The standing diagnostic H1.2 is measured against."""
    fa = json.loads((ARTIFACTS / "h1_1_failure_analysis.json").read_text())
    probe = fa["D2_domain_predictability"]["predict_preparation_from_morphology"]
    assert probe["cv_auc"] > probe["permutation_null_mean_auc"]
    assert probe["permutation_null_p"] < 0.05
    # hematoxylin_mean defines the split; including it would make the probe circular.
    assert "hematoxylin_mean" not in probe["features_used"]


def test_observed_cross_stain_lies_inside_random_partition_spread() -> None:
    """The finding that the headline number is within partition noise."""
    fa = json.loads((ARTIFACTS / "h1_1_failure_analysis.json").read_text())
    d6 = fa["D6_partition_stability"]
    r = d6["random_repartition"]
    obs = d6["observed_mean_cross_c"]
    assert r["p05"] <= obs <= r["p95"], (
        f"observed {obs:.4f} outside random spread [{r['p05']:.4f}, {r['p95']:.4f}]"
    )
    assert d6["observed_percentile_within_random"] > 0.05, (
        "observed value would now be extreme vs random repartitions; the noise conclusion changed"
    )
