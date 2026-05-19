from __future__ import annotations

import numpy as np


def central_region(shape):
    height, width = shape
    y1 = int(height * 0.18)
    y2 = int(height * 0.82)
    x1 = int(width * 0.22)
    x2 = int(width * 0.78)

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

                neighbours = (
                    (current_y - 1, current_x),
                    (current_y + 1, current_x),
                    (current_y, current_x - 1),
                    (current_y, current_x + 1),
                )
                for neighbour_y, neighbour_x in neighbours:
                    in_bounds = 0 <= neighbour_y < height and 0 <= neighbour_x < width
                    if not in_bounds:
                        continue
                    if binary_mask[neighbour_y, neighbour_x] and not visited[neighbour_y, neighbour_x]:
                        visited[neighbour_y, neighbour_x] = True
                        stack.append((neighbour_y, neighbour_x))

            components.append(pixels)

    return components


def component_to_mask(component, shape):
    mask = np.zeros(shape, dtype=bool)
    if not component:
        return mask

    ys = [pixel[0] for pixel in component]
    xs = [pixel[1] for pixel in component]
    mask[ys, xs] = True
    return mask


def disk_offsets(radius):
    if radius <= 0:
        return [(0, 0)]

    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx <= radius * radius:
                offsets.append((dy, dx))
    return offsets


def shifted_mask(mask, dy, dx):
    shifted = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape

    src_y1 = max(0, -dy)
    src_y2 = min(height, height - dy)
    dst_y1 = max(0, dy)
    dst_y2 = min(height, height + dy)
    src_x1 = max(0, -dx)
    src_x2 = min(width, width - dx)
    dst_x1 = max(0, dx)
    dst_x2 = min(width, width + dx)

    if src_y1 < src_y2 and src_x1 < src_x2:
        shifted[dst_y1:dst_y2, dst_x1:dst_x2] = mask[src_y1:src_y2, src_x1:src_x2]
    return shifted


def binary_dilate(mask, radius):
    dilated = np.zeros_like(mask, dtype=bool)
    for dy, dx in disk_offsets(radius):
        dilated |= shifted_mask(mask, dy, dx)
    return dilated


def flood_from_border(traversable):
    height, width = traversable.shape
    outside = np.zeros_like(traversable, dtype=bool)
    stack = []

    for x in range(width):
        if traversable[0, x]:
            stack.append((0, x))
        if traversable[height - 1, x]:
            stack.append((height - 1, x))
    for y in range(height):
        if traversable[y, 0]:
            stack.append((y, 0))
        if traversable[y, width - 1]:
            stack.append((y, width - 1))

    while stack:
        y, x = stack.pop()
        if outside[y, x] or not traversable[y, x]:
            continue
        outside[y, x] = True

        neighbours = (
            (y - 1, x),
            (y + 1, x),
            (y, x - 1),
            (y, x + 1),
        )
        for neighbour_y, neighbour_x in neighbours:
            in_bounds = 0 <= neighbour_y < height and 0 <= neighbour_x < width
            if in_bounds and traversable[neighbour_y, neighbour_x] and not outside[neighbour_y, neighbour_x]:
                stack.append((neighbour_y, neighbour_x))

    return outside


def intracranial_soft_tissue_mask(soft_tissue_mask, bone_mask):
    bone_barrier = binary_dilate(bone_mask, radius=2)
    outside = flood_from_border(~bone_barrier)
    intracranial_candidate = soft_tissue_mask & ~outside

    if int(np.count_nonzero(intracranial_candidate)) < 500:
        return soft_tissue_mask
    return intracranial_candidate


def choose_largest_central_component(binary_mask):
    components = connected_components(binary_mask)
    if not components:
        return np.zeros_like(binary_mask, dtype=bool)

    central = central_region(binary_mask.shape)
    scored_components = []
    for component in components:
        if len(component) < 50:
            continue
        component_mask = component_to_mask(component, binary_mask.shape)
        central_overlap = int(np.count_nonzero(component_mask & central))
        scored_components.append((central_overlap, len(component), component_mask))

    if not scored_components:
        return np.zeros_like(binary_mask, dtype=bool)

    scored_components.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored_components[0][2]


def compute_slice_masks(slice_hu, config):
    head_mask = slice_hu > config.head_min_hu
    bone_mask = (slice_hu > config.bone_min_hu) & head_mask
    soft_tissue_mask = (
        (slice_hu >= config.brain_soft_tissue_min_hu)
        & (slice_hu <= config.brain_soft_tissue_max_hu)
        & head_mask
        & ~bone_mask
    )
    brain_mask = choose_largest_central_component(soft_tissue_mask)

    return {
        "head_mask": head_mask,
        "bone_mask": bone_mask,
        "brain_mask": brain_mask,
        "head_area": int(np.count_nonzero(head_mask)),
        "bone_area": int(np.count_nonzero(bone_mask)),
        "brain_mask_area": int(np.count_nonzero(brain_mask)),
    }


def compute_brain_mask_features(scan_hu_volume, config):
    return [
        compute_slice_masks(slice_hu, config)
        for slice_hu in scan_hu_volume
    ]
