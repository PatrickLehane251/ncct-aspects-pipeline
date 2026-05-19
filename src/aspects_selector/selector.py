from __future__ import annotations

import numpy as np

from .features import compute_slice_areas, compute_slice_features, select_retained_band
from .utils import clamp_index, normalise


def score_ganglionic_candidates(feature_rows, search_indices, config, csf_reliable=True):
    search_rows = [feature_rows[int(index)] for index in search_indices]
    csf_norm = normalise([row["csf_area"] for row in search_rows])
    area_norm = normalise([row["slice_area"] for row in search_rows])
    scores = []

    for row, csf_score, area_score in zip(search_rows, csf_norm, area_norm):
        position_score = 1.0 - abs(row["slice_fraction"] - 0.55) / 0.35
        position_score = max(0.0, min(1.0, position_score))
        component_score = min(1.0, row["csf_component_count"] / 3.0)

        if csf_reliable:
            dark_penalty = max(
                0.0,
                (row["central_dark_fraction"] - config.high_dark_fraction_threshold) * 2.5,
            )
            score = (
                0.35 * float(position_score)
                + 0.25 * float(csf_score)
                + 0.20 * float(area_score)
                + 0.20 * float(component_score)
                - dark_penalty
            )
        else:
            score = (
                0.70 * float(position_score)
                + 0.30 * float(area_score)
            )
        scores.append((score, row))

    scores.sort(key=lambda item: item[0], reverse=True)
    return scores


def fallback_search_indices(feature_rows, config):
    indices = []
    for row in feature_rows:
        slice_fraction = row["slice_fraction"]
        if slice_fraction < config.min_anchor_slice_fraction:
            continue
        if slice_fraction > config.max_anchor_slice_fraction:
            continue
        if row["area_fraction"] < config.fallback_min_area_fraction:
            continue
        indices.append(int(row["slice_index"]))
    return np.array(indices, dtype=int)


def choose_supraganglionic_slice(anchor_index, z_positions, n_slices, config):
    anchor_z = float(z_positions[anchor_index])
    target_z = anchor_z + config.supraganglionic_offset_mm
    candidates = [
        index
        for index in range(anchor_index + 1, n_slices)
        if float(z_positions[index]) >= target_z
    ]
    if candidates:
        return int(candidates[0])

    return clamp_index(anchor_index + 2, n_slices)


def select_aspects_slices(scan_hu_volume, z_positions, config):
    n_slices = len(scan_hu_volume)
    slice_areas, mask_features = compute_slice_areas(scan_hu_volume, config)
    area_threshold, threshold_indices, retained, expanded = select_retained_band(slice_areas, config)
    features = compute_slice_features(scan_hu_volume, slice_areas, mask_features, config)
    retained_dark_fractions = [
        features[int(index)]["central_dark_fraction"]
        for index in retained
    ]
    csf_reliable = float(np.median(retained_dark_fractions)) < config.diffuse_dark_fraction_threshold
    selection_method = "csf_position_area"
    if not csf_reliable:
        selection_method = "dark_fallback_position_area"

    search_indices = expanded
    if not csf_reliable or len(retained) < config.min_retained_slice_count:
        broad_indices = fallback_search_indices(features, config)
        if len(broad_indices) > len(search_indices):
            search_indices = broad_indices

    scored = score_ganglionic_candidates(features, search_indices, config, csf_reliable=csf_reliable)

    if not scored:
        raise RuntimeError("No ganglionic candidates were scored.")

    best_score, best_row = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else best_score
    ganglionic_anchor = int(best_row["slice_index"])
    supraganglionic_slice = choose_supraganglionic_slice(
        ganglionic_anchor,
        z_positions,
        len(scan_hu_volume),
        config,
    )

    return {
        "slice_areas": slice_areas,
        "mask_features": mask_features,
        "features": features,
        "threshold_indices": threshold_indices,
        "retained": retained,
        "expanded": expanded,
        "search_indices": search_indices,
        "scored_candidates": scored,
        "ganglionic_anchor": ganglionic_anchor,
        "ganglionic_slices": [
            clamp_index(ganglionic_anchor - 1, n_slices),
            ganglionic_anchor,
        ],
        "supraganglionic_slice": supraganglionic_slice,
        "supraganglionic_slices": [
            supraganglionic_slice,
            clamp_index(supraganglionic_slice + 1, n_slices),
        ],
        "score": float(best_score),
        "score_margin": float(best_score - second_score),
        "selection_method": selection_method,
        "area_threshold": float(area_threshold),
    }
