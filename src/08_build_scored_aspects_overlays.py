from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from aspects_selector.aspects_regions import ASPECTS_REGIONS, IMAGE_SIDES, brain_bounds, region_level
from aspects_selector.brain_mask import compute_slice_masks
from aspects_selector.config import DEFAULT_OUTPUT_DIR, DEFAULT_SCANS_DIR, PROJECT_ROOT, SelectorConfig
from aspects_selector.dicom_io import load_scan


def load_script_module(filename, module_name):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


atlas_mapping = load_script_module("03_map_aspects_atlas.py", "_atlas_mapping")
DEFAULT_ATLAS_DIR = atlas_mapping.DEFAULT_ATLAS_DIR
ATLAS_AGE_GROUP = atlas_mapping.ATLAS_AGE_GROUP
level_paths = atlas_mapping.level_paths
map_atlas_label_to_patient = atlas_mapping.map_atlas_label_to_patient
orient_atlas_for_patient = atlas_mapping.orient_atlas_for_patient
read_nifti_gz = atlas_mapping.read_nifti_gz


DEFAULT_SELECTION_CSV = DEFAULT_OUTPUT_DIR / "selected_aspects_slices.csv"
DEFAULT_REGION_SCORES_CSV = PROJECT_ROOT / "outputs" / "aspects_atlas_scores" / "aspects_atlas_region_scores.csv"
DEFAULT_CASE_SCORES_CSV = PROJECT_ROOT / "outputs" / "aspects_atlas_scores" / "aspects_atlas_case_scores.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "aspects_atlas_scored_overlays"

STATUS_TO_VALUE = {
    "normal": 1,
    "uncertain": 2,
    "deduct": 3,
}
STATUS_TO_COLOUR = {
    1: "#2ca25f",
    2: "#f0c419",
    3: "#d73027",
}
SIDE_LABEL = {
    "image_left": "L",
    "image_right": "R",
}


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        return list(csv.DictReader(csv_file))


def selected_rows(rows, scan_names):
    if not scan_names:
        return rows
    wanted = set(scan_names)
    return [row for row in rows if row["scan"] in wanted]


def score_index(rows):
    return {
        (row["scan"], row["side"], row["region"]): row
        for row in rows
    }


def case_index(rows):
    return {row["scan"]: row for row in rows}


def atlas_level_arrays(atlas_dir, age_group):
    bgl_image, bgl_label = [
        orient_atlas_for_patient(read_nifti_gz(path))
        for path in level_paths(atlas_dir, "BGL", age_group)
    ]
    sgl_image, sgl_label = [
        orient_atlas_for_patient(read_nifti_gz(path))
        for path in level_paths(atlas_dir, "SGL", age_group)
    ]
    return {
        "ganglionic": (bgl_image, bgl_label),
        "supraganglionic": (sgl_image, sgl_label),
    }


def side_mask(shape, brain_mask, side):
    _, _, _, _, midline_x = brain_bounds(brain_mask)
    _, xx = np.mgrid[: shape[0], : shape[1]]
    if side == "image_right":
        return brain_mask & (xx >= midline_x)
    return brain_mask & (xx <= midline_x)


def scored_status_map(scan, level, mapped_label, brain_mask, scores):
    status_map = np.zeros(mapped_label.shape, dtype=np.uint8)
    for region_index, region in enumerate(ASPECTS_REGIONS, start=1):
        if region_level(region) != level:
            continue
        region_mask = mapped_label == region_index
        for side in IMAGE_SIDES:
            score_row = scores.get((scan, side, region))
            if score_row is None:
                status = "uncertain"
            else:
                status = score_row["deduction_status"]
            status_value = STATUS_TO_VALUE.get(status, STATUS_TO_VALUE["uncertain"])
            status_map[region_mask & side_mask(mapped_label.shape, brain_mask, side)] = status_value
    return status_map


def label_regions(axis, scan, level, mapped_label, brain_mask, scores):
    for region_index, region in enumerate(ASPECTS_REGIONS, start=1):
        if region_level(region) != level:
            continue
        region_mask = mapped_label == region_index
        for side in IMAGE_SIDES:
            mask = region_mask & side_mask(mapped_label.shape, brain_mask, side)
            ys, xs = np.where(mask)
            if len(xs) == 0:
                continue
            score_row = scores.get((scan, side, region))
            status = "uncertain" if score_row is None else score_row["deduction_status"]
            text_colour = "white" if status == "deduct" else "#111111"
            axis.text(
                float(np.mean(xs)),
                float(np.mean(ys)),
                f"{SIDE_LABEL[side]}-{region}",
                color=text_colour,
                fontsize=7,
                ha="center",
                va="center",
                fontweight="bold",
            )


def score_summary(case_row):
    if not case_row:
        return "score summary unavailable"
    return (
        f"left {case_row['image_left_score']} | right {case_row['image_right_score']} | "
        f"lower {case_row['lower_scoring_side']}={case_row['lower_score']}"
    )


def write_scored_overlay(path, scan, scan_hu_volume, selection_row, mapped_by_level, brain_mask_by_level, scores, case_row, config):
    figure, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    panels = [
        ("ganglionic", "BGL", int(selection_row["ganglionic_anchor"])),
        ("supraganglionic", "SGL", int(selection_row["supraganglionic_slice"])),
    ]
    cmap = ListedColormap(["#00000000", STATUS_TO_COLOUR[1], STATUS_TO_COLOUR[2], STATUS_TO_COLOUR[3]])

    for axis, (level, title, slice_index) in zip(axes, panels):
        patient_slice = scan_hu_volume[slice_index]
        mapped_label = mapped_by_level[level]
        brain_mask = brain_mask_by_level[level]
        status_map = scored_status_map(scan, level, mapped_label, brain_mask, scores)

        axis.imshow(patient_slice, cmap="gray", vmin=config.brain_window_min, vmax=config.brain_window_max)
        masked_status = np.ma.masked_where(status_map == 0, status_map)
        axis.imshow(masked_status, cmap=cmap, alpha=0.42, vmin=0, vmax=3)
        for value, colour in STATUS_TO_COLOUR.items():
            mask = status_map == value
            if np.count_nonzero(mask) > 0:
                axis.contour(mask.astype(float), levels=[0.5], colors=[colour], linewidths=0.8)
        label_regions(axis, scan, level, mapped_label, brain_mask, scores)
        axis.set_title(f"{title} slice {slice_index}")
        axis.axis("off")

    legend = [
        Patch(facecolor=STATUS_TO_COLOUR[3], label="deducted"),
        Patch(facecolor=STATUS_TO_COLOUR[2], label="uncertain"),
        Patch(facecolor=STATUS_TO_COLOUR[1], label="not deducted"),
    ]
    figure.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
    figure.suptitle(f"{scan}: provisional ASPECTS scoring overlay ({score_summary(case_row)})")
    figure.tight_layout(rect=[0, 0.05, 1, 0.94])
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build_scored_overlays(
    scans_dir,
    selection_csv,
    region_scores_csv,
    case_scores_csv,
    atlas_dir,
    output_dir,
    age_group,
    scan_names,
    config=None,
):
    config = config or SelectorConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    atlas_arrays = atlas_level_arrays(atlas_dir, age_group)
    scores = score_index(read_csv(region_scores_csv))
    cases = case_index(read_csv(case_scores_csv))
    selection_rows = selected_rows(read_csv(selection_csv), scan_names)

    for selection_row in selection_rows:
        scan = selection_row["scan"]
        print(f"\n=== {scan} ===")
        scan_hu_volume, _, _ = load_scan(scans_dir / scan)
        slice_by_level = {
            "ganglionic": int(selection_row["ganglionic_anchor"]),
            "supraganglionic": int(selection_row["supraganglionic_slice"]),
        }
        mapped_by_level = {}
        brain_mask_by_level = {}
        for level, slice_index in slice_by_level.items():
            atlas_image, atlas_label = atlas_arrays[level]
            patient_slice = scan_hu_volume[slice_index]
            brain_mask = compute_slice_masks(patient_slice, config)["brain_mask"]
            mapped_by_level[level] = map_atlas_label_to_patient(atlas_image, atlas_label, brain_mask)
            brain_mask_by_level[level] = brain_mask

        write_scored_overlay(
            output_dir / f"{scan}_aspects_scored_overlay.png",
            scan,
            scan_hu_volume,
            selection_row,
            mapped_by_level,
            brain_mask_by_level,
            scores,
            cases.get(scan),
            config,
        )
        print("Wrote scored overlay")


def parse_args():
    parser = argparse.ArgumentParser(description="Build scored ASPECTS overlays")
    parser.add_argument("--scan", action="append", default=[], help="scan name to process")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_scored_overlays(
        scans_dir=DEFAULT_SCANS_DIR,
        selection_csv=DEFAULT_SELECTION_CSV,
        region_scores_csv=DEFAULT_REGION_SCORES_CSV,
        case_scores_csv=DEFAULT_CASE_SCORES_CSV,
        atlas_dir=DEFAULT_ATLAS_DIR,
        output_dir=DEFAULT_OUTPUT_DIR,
        age_group=ATLAS_AGE_GROUP,
        scan_names=args.scan,
    )
