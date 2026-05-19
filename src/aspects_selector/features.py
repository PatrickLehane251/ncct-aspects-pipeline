from __future__ import annotations

import numpy as np

from .brain_mask import compute_brain_mask_features
from .utils import choose_largest_contiguous_run, clamp_index


def compute_slice_areas(scan_hu_volume, config):
    mask_features = compute_brain_mask_features(scan_hu_volume, config)
    brain_areas = np.array([
        row["brain_mask_area"]
        for row in mask_features
    ], dtype=int)

    if int(brain_areas.max()) > 0:
        return brain_areas, mask_features

    head_areas = np.array([
        row["head_area"]
        for row in mask_features
    ], dtype=int)
    return head_areas, mask_features


def select_retained_band(slice_areas, config):
    threshold = config.area_threshold * float(slice_areas.max())
    threshold_indices = np.where(slice_areas >= threshold)[0]
    retained = choose_largest_contiguous_run(threshold_indices, slice_areas)

    if len(retained) == 0:
        raise RuntimeError("No retained cranial band was found.")

    expanded_start = clamp_index(int(retained[0]) - config.retained_margin_slices, len(slice_areas))
    expanded_end = clamp_index(int(retained[-1]) + config.retained_margin_slices, len(slice_areas))
    expanded = np.arange(expanded_start, expanded_end + 1, dtype=int)

    return threshold, threshold_indices, retained, expanded


def central_search_box(shape):
    height, width = shape
    y1 = int(height * 0.18)
    y2 = int(height * 0.78)
    x1 = int(width * 0.28)
    x2 = int(width * 0.72)

    mask = np.zeros(shape, dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


def connected_components(binary_mask):
    height, width = binary_mask.shape
    visited = np.zeros_like(binary_mask, dtype=bool)
    components = []

    for y in range(height):
        for x in range(width):
            if not binary_mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            pixels = []

            while stack:
                current_y, current_x = stack.pop()
                pixels.append((current_y, current_x))

                neighbours = [
                    (current_y - 1, current_x),
                    (current_y + 1, current_x),
                    (current_y, current_x - 1),
                    (current_y, current_x + 1),
                ]
                for neighbour_y, neighbour_x in neighbours:
                    in_bounds = 0 <= neighbour_y < height and 0 <= neighbour_x < width
                    if not in_bounds:
                        continue

                    if binary_mask[neighbour_y, neighbour_x] and not visited[neighbour_y, neighbour_x]:
                        visited[neighbour_y, neighbour_x] = True
                        stack.append((neighbour_y, neighbour_x))

            components.append(pixels)

    return components


def plausible_csf_components(slice_hu, config, brain_mask=None):
    mask = (
        (slice_hu >= config.csf_min_hu)
        & (slice_hu <= config.csf_max_hu)
        & central_search_box(slice_hu.shape)
    )
    if brain_mask is not None:
        mask = mask & brain_mask

    components = connected_components(mask)
    height, width = slice_hu.shape
    plausible = []

    for component in components:
        area = len(component)
        if area < 15 or area > 2500:
            continue

        ys = np.array([pixel[0] for pixel in component], dtype=np.float32)
        xs = np.array([pixel[1] for pixel in component], dtype=np.float32)
        centre_x = float(xs.mean())
        centre_y = float(ys.mean())
        bbox_height = max(1.0, float(ys.max() - ys.min() + 1))
        bbox_width = max(1.0, float(xs.max() - xs.min() + 1))
        fill_ratio = area / (bbox_height * bbox_width)

        if not (width * 0.32 <= centre_x <= width * 0.68):
            continue
        if not (height * 0.25 <= centre_y <= height * 0.72):
            continue

        if fill_ratio > 0.85 and area > 600:
            continue

        plausible.append(
            {
                "area": area,
                "centre_x": centre_x,
                "centre_y": centre_y,
                "bbox_width": bbox_width,
                "bbox_height": bbox_height,
                "fill_ratio": fill_ratio,
            }
        )

    return plausible


def compute_slice_features(scan_hu_volume, slice_areas, mask_features, config):
    rows = []
    max_area = max(1, float(slice_areas.max()))
    n_slices = len(scan_hu_volume)

    for slice_index, slice_hu in enumerate(scan_hu_volume):
        mask_row = mask_features[slice_index]
        brain_mask = mask_row["brain_mask"]
        components = plausible_csf_components(slice_hu, config, brain_mask=brain_mask)
        csf_area = sum(component["area"] for component in components)
        largest_component = max([component["area"] for component in components], default=0)
        component_count = len(components)
        slice_fraction = slice_index / max(1, n_slices - 1)
        area_fraction = float(slice_areas[slice_index] / max_area)

        central_box = central_search_box(slice_hu.shape) & brain_mask
        central_box_area = max(1, int(np.count_nonzero(central_box)))
        central_dark_fraction = float(
            np.count_nonzero(
                (slice_hu >= config.csf_min_hu)
                & (slice_hu <= config.csf_max_hu)
                & central_box
            )
        ) / central_box_area

        head_area = max(1, mask_row["head_area"])

        rows.append(
            {
                "slice_index": slice_index,
                "slice_fraction": slice_fraction,
                "slice_area": int(slice_areas[slice_index]),
                "head_area": int(mask_row["head_area"]),
                "brain_mask_area": int(mask_row["brain_mask_area"]),
                "bone_area": int(mask_row["bone_area"]),
                "brain_to_head_ratio": float(mask_row["brain_mask_area"] / head_area),
                "area_fraction": area_fraction,
                "csf_component_count": component_count,
                "csf_area": int(csf_area),
                "largest_csf_component": int(largest_component),
                "central_dark_fraction": central_dark_fraction,
            }
        )

    return rows
