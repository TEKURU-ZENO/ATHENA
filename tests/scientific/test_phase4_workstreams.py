"""Scientific & architectural unit tests for Phase 4 workstreams (P4.1–P4.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from athena_api.main import (
    get_biological_knowledge_graph,
    get_probabilistic_twin_state,
    list_patients,
)
from athena_biology import (
    MeasurementUnitSpace,
    UnitCalibrationError,
    format_spatial_measurement,
    pixels_to_microns,
)
from athena_contracts import KnowledgeGraphEdge, KnowledgeGraphEntity, MolecularAssayStatus, ProvenanceOrigin
from athena_knowledge import BiologicalKnowledgeGraph, build_typed_knowledge_graph
from athena_longitudinal import CTMCFit, N_STATES, fittable_mask
from athena_longitudinal.p4_longitudinal import (
    BayesianCTMCModel,
    ContinuousTimeHMMModel,
    CovariateCTMCModel,
    SemiMarkovSojournModel,
    build_patient_timelines,
)
from athena_omics.p4_molecular import (
    FoldBatchHarmonizer,
    classify_mutation_status,
    classify_rna_assay_status,
    compute_ssgsea_and_footprint_scores,
)
from athena_simulation.reduced_ode import evaluate_reduced_ode_identifiability, simulate_reduced_ode
from athena_twin.p4_probabilistic_twin import StateUpdateEngine, select_modality_submodel
from athena_vision.mpp_calibration import (
    audit_tcga_luad_mpp_status,
    parse_mpp_from_tiff_description,
    verify_calibration_unit_conversion,
)
from athena_vision.p4_architectures import (
    BoundaryCenterUNet,
    CellposeFlowNet,
    ClassBalancedFocalLoss,
    HoVerPhenotypeNet,
    StarDistPhenotypeNet,
    compute_hv_and_boundary_targets,
    decode_hover_instances,
)
from athena_vision.slide_graph import build_slide_graph_from_instances, estimate_required_tiles_for_icc


def test_athena_biology_unit_guard_blocks_uncalibrated_microns() -> None:
    with pytest.raises(UnitCalibrationError):
        pixels_to_microns(50.0, mpp=None)
    with pytest.raises(UnitCalibrationError):
        pixels_to_microns(50.0, mpp=0.0)

    um, space = pixels_to_microns(100.0, mpp=0.25, downsample=2.0)
    assert um == pytest.approx(50.0)
    assert space == MeasurementUnitSpace.MICRON_CALIBRATED

    px_meas = format_spatial_measurement(42.0, mpp=None, is_area=True)
    assert px_meas["unit_space"] == MeasurementUnitSpace.PIXEL_SPACE_ONLY.value
    assert px_meas["units"] == "px^2"


def test_p4_1_pathology_architectures_and_hover_decoding() -> None:
    x = torch.randn(2, 3, 64, 64)
    hover = HoVerPhenotypeNet(pretrained=False, enable_compartment_head=True, enable_boundary_head=True)
    out_h = hover(x)
    assert out_h["seg"].shape == (2, 2, 64, 64)
    assert out_h["hv"].shape == (2, 2, 64, 64)
    assert out_h["cls"].shape == (2, 6, 64, 64)
    assert out_h["comp"].shape == (2, 5, 64, 64)
    assert out_h["bnd"].shape == (2, 3, 64, 64)

    for net, expected_key in (
        (StarDistPhenotypeNet(width=8, n_rays=16), "radial_dists"),
        (CellposeFlowNet(width=8), "flows"),
        (BoundaryCenterUNet(width=8), "center"),
    ):
        o = net(x)
        assert expected_key in o and "cls" in o

    # Synthetic 2-nucleus patch verifies HV target generation, focal loss, and watershed decoding
    inst = np.zeros((64, 64), dtype=np.int32)
    tmap = np.zeros((64, 64), dtype=np.int64)
    inst[10:26, 10:26] = 1
    tmap[10:26, 10:26] = 1
    inst[34:50, 34:50] = 2
    tmap[34:50, 34:50] = 4  # Dead class
    tgts = compute_hv_and_boundary_targets(inst, tmap)
    assert tgts["hv"].shape == (2, 64, 64)
    assert tgts["hv"].min() >= -1.0 and tgts["hv"].max() <= 1.0
    assert (tgts["compartment"] == 4).any()

    seg_p = (inst > 0).astype(np.float32)
    cls_p = np.zeros((6, 64, 64), dtype=np.float32)
    cls_p[0, inst == 0] = 0.99
    cls_p[1, inst == 1] = 0.95
    cls_p[4, inst == 2] = 0.95
    p_inst, p_cls, p_conf, p_prob = decode_hover_instances(seg_p, tgts["hv"], cls_p, min_area=10)
    assert len(p_cls) == 2
    assert set(p_cls.values()) == {1, 4}

    sg = build_slide_graph_from_instances(
        slide_id="SYN-1", patient_key="P-1", inst_map=p_inst, cls_map=p_cls, conf_map=p_conf, prob_map=p_prob, mpp=None
    )
    assert sg.unit_space == MeasurementUnitSpace.PIXEL_SPACE_ONLY.value
    assert sg.aggregated_descriptors["n_cells"] == 2.0

    loss_fn = ClassBalancedFocalLoss(class_weights=torch.ones(6), gamma=2.0)
    val = loss_fn(torch.randn(1, 6, 8, 8), torch.randint(0, 6, (1, 8, 8)))
    assert torch.isfinite(val)


def test_p4_1_mpp_calibration_and_adaptive_sampling() -> None:
    assert parse_mpp_from_tiff_description("Aperio Image Library|MPP = 0.2521|AppMag = 40") == pytest.approx(0.2521)
    assert parse_mpp_from_tiff_description("openslide.mpp-x: 0.499") == pytest.approx(0.499)
    assert parse_mpp_from_tiff_description("No calibration metadata") is None
    assert verify_calibration_unit_conversion()["calibration_math_verified"] is True

    tcga_audit = audit_tcga_luad_mpp_status()
    assert tcga_audit["unit_policy_enforced"] == MeasurementUnitSpace.PIXEL_SPACE_ONLY.value

    prop = estimate_required_tiles_for_icc(single_tile_icc=0.25, target_icc=0.75)
    assert prop["required_tiles"] == 9 and prop["achievable_within_budget"] is True
    assert estimate_required_tiles_for_icc(single_tile_icc=-0.1)["achievable_within_budget"] is False


def test_p4_2_patient_timelines_and_reduced_ode_identifiability() -> None:
    timelines = build_patient_timelines(min_observations=1)
    assert len(timelines) > 100
    assert any(len(t.missingness_history) > 0 for t in timelines)

    b_vals = simulate_reduced_ode(np.array([0.0, 56.0, 112.0]), {"g": 0.015, "kappa": 0.025}, model_tier="tier1a_2param")
    assert len(b_vals) == 3 and np.all(np.isfinite(b_vals)) and np.all(b_vals > 0)

    res = evaluate_reduced_ode_identifiability([364.0, 728.0, 1092.0, 1456.0], model_tier="tier1a_2param")
    assert res["identifiability_report"]["origin"] == ProvenanceOrigin.SIMULATED_MECHANISTIC.value
    assert res["identifiability_report"]["structural_identifiability"]["jacobian_rank"] == 2


def test_p4_3_six_state_molecular_missingness_harmonization_and_kg() -> None:
    assert classify_rna_assay_status(None, patient_rna_profiled=False) == MolecularAssayStatus.NOT_MEASURED
    assert classify_rna_assay_status(0.0, patient_rna_profiled=True) == MolecularAssayStatus.BELOW_DETECTION
    assert classify_rna_assay_status(5.0, patient_rna_profiled=True, assay_qc_pass=False) == MolecularAssayStatus.LOW_QUALITY_ASSAY
    assert classify_rna_assay_status(5.0, patient_rna_profiled=True, access_restricted=True) == MolecularAssayStatus.MISSING_DATA_ACCESS
    assert classify_mutation_status(0.0, patient_sequenced=True) == MolecularAssayStatus.PATIENT_ABSENT

    # Unprofiled row must remain NaN through ssGSEA & footprint scoring (zero imputation leakage)
    df = pd.DataFrame(
        [[5.0, 6.0, 4.0, 7.0], [4.0, 5.5, 6.0, 6.5], [np.nan, np.nan, np.nan, np.nan]],
        columns=["EGFR", "KRAS", "PTEN", "TP53"],
    )
    ss, fp, se = compute_ssgsea_and_footprint_scores(df, {"P1": ["EGFR", "KRAS"], "P2": ["PTEN", "TP53"]}, n_boot=10)
    assert np.isnan(ss.iloc[2]).all() and np.isnan(fp.iloc[2]).all() and np.isnan(se.iloc[2]).all()

    X = np.vstack([np.random.default_rng(1).normal(10.0, 2.0, (20, 4)), np.random.default_rng(2).normal(2.0, 0.5, (20, 4))])
    coh = np.array(["A"] * 20 + ["B"] * 20)
    harm = FoldBatchHarmonizer().fit(X, coh).transform(X, coh)
    raw_gap = abs(X[:20].mean() - X[20:].mean())
    harm_gap = abs(harm[:20].mean() - harm[20:].mean())
    assert harm_gap < raw_gap * 0.25

    kg = build_typed_knowledge_graph()
    audit = kg.audit_provenance()
    assert audit["all_edges_provenance_verified"] is True
    assert audit["n_edges"] >= 30
    with pytest.raises(ValueError):
        kg.add_edge(
            KnowledgeGraphEdge(
                source_id="GENE::EGFR",
                target_id="PROT::EGFR",
                relation_type="TEST",
                source_db="",
                provenance_origin=ProvenanceOrigin.PRIOR_HEURISTIC,
                evidence_strength="high",
                version="v1",
            )
        )


def test_p4_4_probabilistic_twin_immutability_abstention_and_api() -> None:
    Q = np.zeros((N_STATES, N_STATES), dtype=float)
    for i in range(N_STATES - 1):
        for j in range(N_STATES):
            if i != j:
                Q[i, j] = 0.001
        Q[i, i] = -float(Q[i].sum())
    fit = CTMCFit(Q=Q, mask=fittable_mask(), report_mask=fittable_mask(), counts=np.zeros((N_STATES, N_STATES), dtype=int), n_parameters=16, converged=True, neg_log_likelihood=0.0)
    engine = StateUpdateEngine(ctmc_fit=fit, conformal_qhat=0.90)

    s1 = engine.ingest_evidence(patient_key="P-TEST", timestamp_day=0.0, evidence_id="e1", clinical_state={"stage_numeric": 2.0}, disease_response="TF")
    s2 = engine.ingest_evidence(patient_key="P-TEST", timestamp_day=180.0, evidence_id="e2", disease_response="WT")
    assert s1.state_version == 1 and s2.state_version == 2
    assert len(engine.get_history("P-TEST")) == 2
    assert s1.mechanistic_latent_state is None and s2.mechanistic_latent_state is None
    assert s2.molecular_state is None and s2.pathology_state is None
    assert len(engine.ledger.records) == 1

    # Non-monotonic timestamp and empty evidence trigger abstention
    s_bad = engine.ingest_evidence(patient_key="P-TEST", timestamp_day=90.0, evidence_id="e3", disease_response="CR")
    assert s_bad.abstained is True and "NON_MONOTONIC" in s_bad.abstention_reason
    s_empty = engine.ingest_evidence(patient_key="P-EMPTY", timestamp_day=0.0, evidence_id="e0")
    assert s_empty.abstained is True
    assert select_modality_submodel(["clinical"]) == "clinical_baseline_only"

    # API surface check for P4-405 & Phase 4 hardening Findings 1-3, 6
    kg_resp = get_biological_knowledge_graph()
    assert kg_resp["audit"]["all_edges_provenance_verified"] is True
    assert "epistemic_status_counts" in kg_resp["audit"]
    assert all(e["source_id_ref"] and e["last_reviewed_utc"] for e in kg_resp["edges"])

    # Duplicate evidence ingestion must be idempotent (Finding 2): version stays at 3 (after e1, e2, e3)
    s2_dup = engine.ingest_evidence(patient_key="P-TEST", timestamp_day=180.0, evidence_id="e2", disease_response="WT")
    assert s2_dup.state_version == 3 and len(engine.get_history("P-TEST")) == 3

    # Locked pathology capability must NEVER activate multimodal pathology submodel (Finding 1)
    assert (
        select_modality_submodel(
            ["clinical", "longitudinal", "molecular", "pathology"],
            active_capabilities=["LONGITUDINAL_STATE_FORECAST_VALIDATED"],
        )
        == "clinical_longitudinal_molecular_ctmc"
    )

    pkey = list_patients(cohort=None, wsi_only=False, limit=1)["patients"][0]["patient_key"]
    twin_resp = get_probabilistic_twin_state(pkey)
    assert twin_resp["model_name"] == "Probabilistic Patient-State Model — Categorical Longitudinal Evidence"
    assert twin_resp["capability_gate_verified"] == "LONGITUDINAL_STATE_FORECAST_VALIDATED"
    assert twin_resp["version_count"] >= 1
    assert twin_resp["state_estimate"]["mechanistic_latent_state"] is None


def test_p4_hardening_twin_api_returns_423_when_capability_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 1 regression guard: twin-state API must return HTTP 423 when required capability is locked."""
    import athena_api.main as api_mod
    from athena_registry import CapabilityGateLockedError
    from fastapi import HTTPException

    def _always_locked(*args, **kwargs):
        raise CapabilityGateLockedError("LONGITUDINAL_STATE_FORECAST_VALIDATED locked for test")

    monkeypatch.setattr(api_mod, "require_capability", _always_locked)
    pkey = list_patients(cohort=None, wsi_only=False, limit=1)["patients"][0]["patient_key"]
    with pytest.raises(HTTPException) as exc_info:
        api_mod.get_probabilistic_twin_state(pkey)
    assert exc_info.value.status_code == 423


def test_p4_hardening_molecular_biological_preservation() -> None:
    """Finding 4 guard: batch harmonization must preserve known LUAD mutation-expression contrasts."""
    from athena_omics.p4_molecular import run_p4_h3_1_molecular_validation

    report = run_p4_h3_1_molecular_validation()
    bp = report["biological_preservation"]
    assert bp["median_within_cohort_gene_spearman"] > 0.90
    assert "mut_KEAP1_vs_NQO1" in bp["known_mutation_expression_contrasts"]
    assert bp["known_mutation_expression_contrasts"]["mut_KEAP1_vs_NQO1"]["direction_preserved"] is True
    # PI3K_AKT_mTOR_Pathway negative agreement must be surfaced transparently in warnings
    assert any("PI3K_AKT_mTOR_Pathway" in w for w in report["pathway_agreement_warnings"])
