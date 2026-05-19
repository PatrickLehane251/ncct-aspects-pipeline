from __future__ import annotations

import numpy as np


GANGLIONIC_REGIONS = ("C", "L", "IC", "I", "M1", "M2", "M3")
SUPRAGANGLIONIC_REGIONS = ("M4", "M5", "M6")
ASPECTS_REGIONS = GANGLIONIC_REGIONS + SUPRAGANGLIONIC_REGIONS
IMAGE_SIDES = ("image_left", "image_right")


def brain_bounds(brain_mask):
    ys, xs = np.where(brain_mask)
    if len(xs) == 0:
        height, width = brain_mask.shape
        return 0, width - 1, 0, height - 1, width // 2

    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())
    midline_x = int(round((x_min + x_max) / 2))
    return x_min, x_max, y_min, y_max, midline_x


def region_level(region_name):
    if region_name in GANGLIONIC_REGIONS:
        return "ganglionic"
    return "supraganglionic"


def measure_mask(slice_hu, mask):
    values = slice_hu[mask]
    if len(values) == 0:
        return {
            "pixel_count": 0,
            "mean_hu": "",
            "median_hu": "",
            "std_hu": "",
        }

    return {
        "pixel_count": int(len(values)),
        "mean_hu": float(np.mean(values)),
        "median_hu": float(np.median(values)),
        "std_hu": float(np.std(values)),
    }
