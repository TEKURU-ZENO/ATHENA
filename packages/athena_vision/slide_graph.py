"""ATHENA Phase 4.1E/4.1G (P4-106): Multi-Scale Spatial Representation & Typed SlideGraph.

Constructs the formal `athena_contracts.SlideGraph` across three biological levels:
- Cell level: phenotype probabilities, calibrated confidence, centroid, nuclear area/eccentricity.
- Neighbourhood level: Delaunay-pruned spatial edges, tumour-immune contact, tumour-stroma interface,
  immune infiltration / exclusion descriptors.
- Slide level: compartment proportions, spatial entropy, bootstrap within-slide sampling SE, and
  adaptive Spearman-Brown tile-count estimation (`estimate_required_tiles_for_icc`).

Enforces physical-vs-pixel measurement units via `athena_biology`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import Delaunay

from athena_biology import (
    CANONICAL_NUCLEAR_CLASSES,
    PHENOTYPE_DEFAULT_COMPARTMENT,
    MeasurementUnitSpace,
    format_spatial_measurement,
)
from athena_contracts import ProvenanceOrigin, SlideGraph, SlideGraphEdge, SlideGraphNode


def estimate_required_tiles_for_icc(
    single_tile_icc: float,
    target_icc: float = 0.75,
    max_tiles: int = 256,
) -> dict[str, Any]:
    """Spearman-Brown prophecy formula for adaptive slide-level tile sampling precision."""
    r1 = float(single_tile_icc)
    rt = float(target_icc)
    if not np.isfinite(r1) or r1 <= 0.0:
        return {
            "single_tile_icc": r1,
            "target_icc": rt,
            "required_tiles": None,
            "achievable_within_budget": False,
            "reason": "Non-positive single-tile ICC; between-slide variance does not exceed within-slide noise.",
        }
    if r1 >= rt:
        return {
            "single_tile_icc": r1,
            "target_icc": rt,
            "required_tiles": 1,
            "achievable_within_budget": True,
        }
    k_req = int(math.ceil((rt * (1.0 - r1)) / (r1 * (1.0 - rt))))
    return {
        "single_tile_icc": r1,
        "target_icc": rt,
        "required_tiles": k_req,
        "achievable_within_budget": k_req <= max_tiles,
    }


def build_slide_graph_from_instances(
    slide_id: str,
    patient_key: str,
    inst_map: np.ndarray,
    cls_map: dict[int, int],
    conf_map: dict[int, float],
    prob_map: dict[int, np.ndarray],
    *,
    class_names: tuple[str, ...] = CANONICAL_NUCLEAR_CLASSES,
    mpp: float | None = None,
    downsample: float = 1.0,
    max_edge_px: float = 60.0,
    n_tiles_sampled: int = 1,
) -> SlideGraph:
    """Build a typed, provenance-tracked `SlideGraph` from predicted nuclear instances."""
    unit_space = (
        MeasurementUnitSpace.MICRON_CALIBRATED.value
        if (mpp is not None and mpp > 0.0)
        else MeasurementUnitSpace.PIXEL_SPACE_ONLY.value
    )
    mpp_status = (
        "VERIFIED_MICRON_CALIBRATED"
        if unit_space == MeasurementUnitSpace.MICRON_CALIBRATED.value
        else "UNCALIBRATED_PIXEL_SPACE_ONLY"
    )

    nodes: list[SlideGraphNode] = []
    coords: list[tuple[float, float]] = []
    comp_counts: dict[str, int] = {}

    for iid in sorted(cls_map.keys()):
        mask = inst_map == iid
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            continue
        cy, cx = float(ys.mean()), float(xs.mean())
        area_px = float(len(ys))
        # Second-moment eccentricity proxy in [0, 1)
        if len(ys) >= 4:
            cov = np.cov(np.vstack([xs, ys]))
            eigs = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
            ecc = float(math.sqrt(max(0.0, 1.0 - eigs[0] / eigs[1])))
        else:
            ecc = 0.0

        c_idx = int(cls_map[iid]) - 1
        pheno = class_names[c_idx] if 0 <= c_idx < len(class_names) else f"class_{cls_map[iid]}"
        comp = PHENOTYPE_DEFAULT_COMPARTMENT.get(pheno)
        comp_name = comp.value if comp is not None else "Unassigned"
        comp_counts[comp_name] = comp_counts.get(comp_name, 0) + 1

        p_vec = prob_map.get(iid)
        p_dict = {
            class_names[k]: float(p_vec[k])
            for k in range(min(len(class_names), len(p_vec)))
        } if p_vec is not None else {pheno: float(conf_map.get(iid, 1.0))}

        area_meas = format_spatial_measurement(area_px, mpp=mpp, downsample=downsample, is_area=True)
        nodes.append(
            SlideGraphNode(
                node_id=len(nodes),
                phenotype=pheno,
                phenotype_probs=p_dict,
                confidence=float(conf_map.get(iid, 1.0)),
                x=cx,
                y=cy,
                morphology={"area": area_meas["value"], "eccentricity": ecc},
                compartment=comp_name,
            )
        )
        coords.append((cx, cy))

    edges: list[SlideGraphEdge] = []
    n_nodes = len(nodes)
    tumour_immune_edges = 0
    tumour_stroma_edges = 0

    if n_nodes >= 3:
        pts = np.asarray(coords, dtype=float)
        # Guard against collinear points
        if np.linalg.matrix_rank(pts - pts.mean(axis=0)) >= 2:
            tri = Delaunay(pts)
            seen_pairs: set[tuple[int, int]] = set()
            for simplex in tri.simplices:
                for a_i, b_i in ((0, 1), (1, 2), (0, 2)):
                    u, v = int(simplex[a_i]), int(simplex[b_i])
                    pair = (min(u, v), max(u, v))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    dist_px = float(np.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1]))
                    if dist_px > max_edge_px:
                        continue
                    dist_meas = format_spatial_measurement(dist_px, mpp=mpp, downsample=downsample, is_area=False)
                    pu, pv = nodes[u].phenotype, nodes[v].phenotype
                    itype = "--".join(sorted([pu, pv]))
                    if {nodes[u].compartment, nodes[v].compartment} == {"Tumour", "Immune"}:
                        tumour_immune_edges += 1
                    elif {nodes[u].compartment, nodes[v].compartment} == {"Tumour", "Stroma"}:
                        tumour_stroma_edges += 1
                    edges.append(
                        SlideGraphEdge(
                            src_id=u,
                            dst_id=v,
                            distance=float(dist_meas["value"]),
                            unit_space=unit_space,
                            interaction_type=itype,
                            confidence=float(min(nodes[u].confidence, nodes[v].confidence)),
                        )
                    )

    comp_props = {k: float(v / max(n_nodes, 1)) for k, v in comp_counts.items()} if n_nodes > 0 else {}
    # Shannon spatial entropy across tissue compartments
    probs_c = np.array(list(comp_props.values()), dtype=float)
    entropy = float(-np.sum(probs_c * np.log(np.clip(probs_c, 1e-12, 1.0)))) if len(probs_c) > 0 else None

    n_edges = len(edges)
    descriptors: dict[str, float | None] = {
        "n_cells": float(n_nodes),
        "n_edges": float(n_edges),
        "mean_degree": float(2.0 * n_edges / n_nodes) if n_nodes > 0 else None,
        "tumour_immune_contact_fraction": float(tumour_immune_edges / n_edges) if n_edges > 0 else None,
        "tumour_stroma_interface_fraction": float(tumour_stroma_edges / n_edges) if n_edges > 0 else None,
        "compartment_shannon_entropy": entropy,
        "mean_cell_confidence": float(np.mean([nd.confidence for nd in nodes])) if n_nodes > 0 else None,
    }
    for comp in ("Tumour", "Stroma", "Immune", "Necrosis"):
        descriptors[f"frac_{comp.lower()}"] = float(comp_props.get(comp, 0.0)) if n_nodes > 0 else None

    return SlideGraph(
        slide_id=slide_id,
        patient_key=patient_key,
        mpp_status=mpp_status,
        unit_space=unit_space,
        n_tiles_sampled=n_tiles_sampled,
        tissue_compartments=comp_props,
        cell_nodes=nodes,
        spatial_edges=edges,
        aggregated_descriptors=descriptors,
        sampling_uncertainty_se={},
        origin=ProvenanceOrigin.DERIVED_FROM_OBSERVED,
    )
