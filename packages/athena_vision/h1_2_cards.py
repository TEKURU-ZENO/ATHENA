"""ATHENA WS1 Stage 3.1C: H1.2 model card, experiment card and governance run manifest.

Emitted only after the locked fold3 evaluation, so every number in the cards is the number
that was actually reported, not a projection.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

from .h1_2_experiment import LITERATURE_REFERENCE, PRIMARY_METRIC, REGISTERED_THRESHOLD  # noqa: E402
from .pannuke_data import FOLD_SHA256, PANNUKE_CLASSES  # noqa: E402


def _runtime_versions() -> dict[str, str]:
    import numpy, scipy, skimage, sklearn, torch  # noqa: E401

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "scikit_image": skimage.__version__,
        "torch": torch.__version__,
        "cuda_device": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
    }


def build_h1_2_model_card(write: bool = True) -> dict[str, Any]:
    rep = json.loads((ARTIFACTS / "h1_2_report.json").read_text())
    val = json.loads((ARTIFACTS / "h1_2_validation_report.json").read_text())
    test = rep["locked_test_fold3"]["overall"]
    lung = rep["locked_test_fold3"].get("lung_subset", {})
    gate = rep["h1_2_acceptance_gate_evaluation"]

    stability_path = ARTIFACTS / "h1_2_luad_stability.json"
    stability = json.loads(stability_path.read_text()) if stability_path.exists() else None

    card: dict[str, Any] = {
        "schema_version": "1.1.0",
        "platform": "ATHENA Phase 3 — WS1 Stage 3.1C",
        "model_name": "H1.2 PhenotypeUNet (5-class nuclear phenotyping)",
        "hypothesis_id": "H1.2",
        "origin": "DERIVED_FROM_OBSERVED",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "intended_use": (
            "Research-only nuclear instance segmentation and 5-class phenotyping of H&E tissue, "
            "producing calibrated per-nucleus phenotype probabilities and pixel-space spatial "
            "graphs for downstream WS1 analysis."
        ),
        "prohibited_uses": [
            "Clinical diagnosis, grading, or individual patient prognosis.",
            "Asserting immunological subtype from the Inflammatory class, or malignancy from the "
            "Epithelial class; PanNuke labels are morphological categories annotated by "
            "pathologists, not immunophenotypes.",
            "Any micron-denominated spatial measurement; MPP is uncalibrated and all distances "
            "are pixel-space.",
            "Direct transfer of PanNuke-trained phenotype calls to LUAD survival modelling "
            "without the reproducibility and acquisition checks in P3-104.",
        ],
        "architecture": {
            "family": "multi-head U-Net, 4 levels",
            "heads": {
                "seg": "2 logits, nucleus vs background",
                "dist": "1 scalar, per-instance normalized distance transform",
                "cls": "6 logits, background + 5 phenotypes",
            },
            "instance_recovery": "marker-controlled watershed, markers from the distance head",
            "width": val["config"]["width"],
            "selected_epoch": val["selected_epoch"],
            "rationale": (
                "A single normalized-distance head replaces HoVer-Net's horizontal/vertical map "
                "regression to fit an 8 GB laptop GPU while retaining marker-based separation of "
                "touching nuclei."
            ),
        },
        "training_data": {
            "dataset": "RationAI/PanNuke",
            "license": "CC-BY-NC-SA-4.0 (non-commercial)",
            "train_split": "fold1 (2,656 patches / 63,218 nuclei) — gradient updates only",
            "selection_split": "fold2 (2,523 patches / 59,872 nuclei) — epoch and threshold selection",
            "locked_test_split": "fold3 (2,722 patches / 66,654 nuclei) — single evaluation",
            "sha256": {f"fold{k}": v for k, v in FOLD_SHA256.items()},
            "survival_linkage": "NONE_PROHIBITED — never merged into the LUAD survival cohort",
            "class_balance_note": (
                "Dead is ~1.5% of instances. Inverse-sqrt pixel-frequency class weighting was "
                "applied; per-class metrics are reported separately because a global score hides "
                "rare-class failure."
            ),
        },
        "evaluation": {
            "primary_metric": f"{PRIMARY_METRIC} (patch-first, PanNuke convention)",
            "primary_value_locked_test": test[PRIMARY_METRIC],
            "registered_threshold": REGISTERED_THRESHOLD,
            "verdict": gate["verdict"],
            "mpq_patch_first": test["mpq_patch_first"],
            "mpq_class_first": test["mpq_class_first"],
            "mpq_aggregation": test["mpq_aggregation"],
            "binary_pq": test["binary_pq"],
            "binary_dq": test["binary_dq"],
            "binary_sq": test["binary_sq"],
            "mean_aji": test["mean_aji"],
            "detection_f1": test["detection"]["f1"],
            "multiclass_detection_f1": test["multiclass_detection"]["f1"],
            "per_class_pq": test["per_class_pq"],
            "per_class_classification": test["phenotype_classification"]["per_class"],
            "confusion_matrix": test["phenotype_classification"]["confusion_matrix"],
            "confusion_labels": PANNUKE_CLASSES,
            "calibration_ece": test["calibration"]["ece"],
            "literature_reference": LITERATURE_REFERENCE,
        },
        "lung_subset_diagnostic": {
            "n_patches": lung.get("n_patches", 0),
            "binary_pq": lung.get("binary_pq"),
            "detection_f1": (lung.get("detection") or {}).get("f1"),
            "multiclass_detection_f1": (lung.get("multiclass_detection") or {}).get("f1"),
            "per_class_pq": lung.get("per_class_pq"),
            "mpq_reported_but_not_comparable": lung.get("mpq"),
            "status": "DIAGNOSTIC ONLY — not a registered acceptance criterion",
            "mpq_scale_warning": (
                "Epithelial has ZERO ground-truth instances in every lung patch of folds 2 and 3, "
                "so lung mPQ is averaged over a different class set than the global mPQ and is "
                "discontinuous in a single Epithelial prediction. Read lung bPQ and detection F1 "
                "instead; lung mPQ is recorded for completeness, not for comparison."
            ),
            "caveat": rep["interpretation_caveat"],
        },
        "known_limitations": [
            "PanNuke is pan-cancer across 19 tissues; lung is under 2% of patches, so a global "
            "score does not establish LUAD-specific validity.",
            "The Dead class is rare and its per-class metrics carry wide uncertainty.",
            "Phenotype labels are pathologist-annotated morphological categories; they do not "
            "establish cell lineage or immune subtype.",
            "Trained at PanNuke's native magnification (40x). All 1,014 TCGA-LUAD tiles were "
            "verified to come from each slide's maximum DeepZoom level, so they are native and "
            "not downsampled; but TCGA mixes 20x and 40x objectives and MPP is uncalibrated, so "
            "a residual per-slide scale difference of up to 2x cannot be ruled out. Tiles are "
            "centre-cropped rather than rescaled for this reason.",
            "No tissue-compartment (tumour / stroma / immune / necrosis) segmentation is "
            "included; nucleus class is not a compartment label.",
            (
                "A high cross-tile reproducibility figure for a class the model predicts poorly "
                "measures reproducible BIAS, not reproducible biology: a class that is wrong the "
                "same way on both tile halves correlates well with itself. This applies "
                "specifically to frac_dead (r=0.913 with mean absolute difference 0.091, from a "
                "class whose locked-test PQ is 0.072 and precision 0.423) and it must not be "
                "quoted as evidence of Dead-phenotype validity."
            ),
            (
                "Cross-tile reproducibility of local spatial contact is LOW (r=0.438 vs the 0.85 "
                "criterion), while cross-stain is high (r=0.913). Three tiles do not characterise "
                "a slide for local spatial features. The v2.4 heuristic baseline scored 0.857 on "
                "the analogous feature because gross size distribution is smooth across regions, "
                "whereas neoplastic-immune contact is genuinely heterogeneous within a tumour. "
                "Downstream spatial-graph work must sample more tiles or model that heterogeneity "
                "explicitly rather than averaging it away."
            ),
        ],
    }

    if stability is not None:
        crit = stability["registered_criterion"]
        card["luad_reproducibility"] = {
            "n_slides": stability["n_slides_evaluated"],
            "primary_metric": stability["primary_stability_metric"],
            "cross_tile_pearson_r": crit["cross_tile_value"],
            "cross_tile_threshold": crit["cross_tile_threshold"],
            "cross_tile_pass": crit["cross_tile_pass"],
            "cross_stain_pearson_r": crit["cross_stain_value"],
            "cross_stain_threshold": crit["cross_stain_threshold"],
            "cross_stain_pass": crit["cross_stain_pass"],
            "acquisition_readout_probe": stability.get("acquisition_readout_probe"),
            "caveat": stability["caveat"],
        }

    if write:
        (ARTIFACTS / "h1_2_model_card.json").write_text(json.dumps(card, indent=2, default=float))
    return card


def build_h1_2_experiment_card(write: bool = True) -> dict[str, Any]:
    from athena_registry import current_git_commit_sha

    val = json.loads((ARTIFACTS / "h1_2_validation_report.json").read_text())
    card = {
        "experiment_id": "EXP-ATHENA-WS1-H1.2-PHENOTYPING",
        "phase_tag": "phase3.1c-multiclass-nuclear-phenotyping",
        "hypothesis_id": "H1.2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_commit_sha": current_git_commit_sha(),
        "primary_seed": val["config"]["seed"],
        "pannuke_sha256": {f"fold{k}": v for k, v in FOLD_SHA256.items()},
        "split_protocol": {
            "fold1": "BENCHMARK_TRAIN — gradient updates only, never evaluated",
            "fold2": "BENCHMARK_TRAIN — hyper-parameters, epoch selection, postprocess thresholds",
            "fold3": "BENCHMARK_TEST — one locked evaluation, no tuning, no reselection",
        },
        "metric_prespecification": {
            "primary": PRIMARY_METRIC,
            "registered_threshold": REGISTERED_THRESHOLD,
            "fixed_before_locked_test": True,
            "note": (
                "The primary metric was fixed in packages/athena_vision/h1_2_experiment.py before "
                "fold3 was read, precisely so the reported metric could not be chosen after "
                "seeing which one cleared the threshold."
            ),
        },
        "runtime_versions": _runtime_versions(),
        "reproduction_commands": [
            "python scripts/fetch_phase3_ws1_pannuke.py",
            "python scripts/run_h1_2_experiment.py --stage cache",
            "python scripts/run_h1_2_experiment.py --stage train",
            "python scripts/run_h1_2_experiment.py --stage freeze",
            "python scripts/run_h1_2_experiment.py --stage test",
            "python scripts/run_h1_2_experiment.py --stage stability",
            "python -m pytest tests/ -q",
        ],
    }
    if write:
        (ARTIFACTS / "h1_2_experiment_card.json").write_text(json.dumps(card, indent=2, default=float))
    return card


def emit_h1_2_run_manifest(write: bool = True) -> dict[str, Any]:
    """Governance run manifest, matching the H1.1 run-manifest convention."""
    from athena_registry import prepare_registered_run, save_run_manifest

    rep = json.loads((ARTIFACTS / "h1_2_report.json").read_text())
    gate = rep["h1_2_acceptance_gate_evaluation"]
    test = rep["locked_test_fold3"]["overall"]

    seed = rep["frozen_config"]["config"]["seed"]
    _spec, manifest = prepare_registered_run(
        hypothesis_id="H1.2",
        provenance_origins=["OBSERVED_EXTERNAL", "DERIVED_FROM_OBSERVED"],
        seed=seed,
        # fold3 is deliberately absent from tuning_datasets: it permits no hyper-parameter
        # tuning, and fold1 is absent from evaluation_datasets: it permits no evaluation.
        tuning_datasets=["PANNUKE-FOLD1", "PANNUKE-FOLD2"],
        evaluation_datasets=["PANNUKE-FOLD2", "PANNUKE-FOLD3"],
        model_version="ws1-h1.2-phenotype-unet-locked-test-v1",
        parameter_version=f"frozen-epoch{rep['frozen_config']['selected_epoch']}-seed{seed}",
        notes=(
            "P3-103: single locked evaluation on PanNuke fold3 (2,722 patches). "
            f"Primary {PRIMARY_METRIC}={test[PRIMARY_METRIC]:.4f} vs threshold "
            f"{REGISTERED_THRESHOLD}; verdict {gate['verdict']}."
        ),
    )
    metrics = {
        PRIMARY_METRIC: test[PRIMARY_METRIC],
        "binary_pq": test["binary_pq"],
        "mean_aji": test["mean_aji"],
        "detection_f1": test["detection"]["f1"],
        "multiclass_detection_f1": test["multiclass_detection"]["f1"],
        "per_class_pq": test["per_class_pq"],
        "calibration_ece": test["calibration"]["ece"],
        "verdict": gate["verdict"],
    }
    if write:
        path = save_run_manifest(manifest, metrics=metrics, status="COMPLETED")
        print(f"[H1.2] run manifest -> {path}")
    return manifest.model_dump(mode="json")
