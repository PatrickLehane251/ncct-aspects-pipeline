from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from aspects_selector.aspects_regions import ASPECTS_REGIONS, IMAGE_SIDES, brain_bounds, measure_mask, region_level
from aspects_selector.brain_mask import compute_slice_masks
from aspects_selector.config import DEFAULT_OUTPUT_DIR, DEFAULT_SCANS_DIR, PROJECT_ROOT, SelectorConfig
from aspects_selector.dicom_io import load_scan
from aspects_selector.utils import write_csv


def load_script_module(filename, module_name):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


atlas_mapping = load_script_module("03_map_aspects_atlas.py", "_atlas_mapping")
ATLAS_MAPPING_METHOD = atlas_mapping.ATLAS_MAPPING_METHOD
DEFAULT_ATLAS_DIR = atlas_mapping.DEFAULT_ATLAS_DIR
ATLAS_AGE_GROUP = atlas_mapping.ATLAS_AGE_GROUP
REGION_NAMES = atlas_mapping.REGION_NAMES
ATLAS_SOURCE_AUTHORS = atlas_mapping.ATLAS_SOURCE_AUTHORS
ATLAS_SOURCE_LABEL = atlas_mapping.ATLAS_SOURCE_LABEL
ATLAS_SOURCE_LICENSE = atlas_mapping.ATLAS_SOURCE_LICENSE
ATLAS_SOURCE_NAME = atlas_mapping.ATLAS_SOURCE_NAME
ATLAS_SOURCE_URL = atlas_mapping.ATLAS_SOURCE_URL
level_paths = atlas_mapping.level_paths
map_atlas_label_to_patient = atlas_mapping.map_atlas_label_to_patient
orient_atlas_for_patient = atlas_mapping.orient_atlas_for_patient
read_nifti_gz = atlas_mapping.read_nifti_gz
read_selection_rows = atlas_mapping.read_selection_rows
selected_rows = atlas_mapping.selected_rows
write_overlay = atlas_mapping.write_overlay


DEFAULT_ATLAS_REGION_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "aspects_atlas_regions"
DEFAULT_SELECTION_CSV = DEFAULT_OUTPUT_DIR / "selected_aspects_slices.csv"


REGION_IDS = {name: label for label, name in REGION_NAMES.items()}


def side_mask(shape, brain_mask, side):
    _, _, _, _, midline_x = brain_bounds(brain_mask)
    _, xx = np.mgrid[: shape[0], : shape[1]]
    if side == "image_right":
        return brain_mask & (xx >= midline_x)
    return brain_mask & (xx <= midline_x)


def tissue_valid_mask(slice_hu, brain_mask, config):
    return (
        brain_mask
        & (slice_hu >= config.region_valid_min_hu)
        & (slice_hu <= config.region_valid_max_hu)
    )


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


def difference(first, second):
    if first == "" or second == "":
        return ""
    return float(first - second)


def comparison_rows(scan_name, region_name, slice_index, slice_hu, mapped_label, brain_mask, config):
    region_id = REGION_IDS[region_name]
    raw_region_mask = mapped_label == region_id
    valid_mask = tissue_valid_mask(slice_hu, brain_mask, config)
    side_measurements = {}

    for side in IMAGE_SIDES:
        raw_side_mask = raw_region_mask & side_mask(slice_hu.shape, brain_mask, side)
        valid_side_mask = raw_side_mask & valid_mask
        raw_measurement = measure_mask(slice_hu, raw_side_mask)
        valid_measurement = measure_mask(slice_hu, valid_side_mask)
        valid_fraction = valid_measurement["pixel_count"] / max(1, raw_measurement["pixel_count"])

        side_measurements[side] = {
            "raw_mask": raw_side_mask,
            "valid_mask": valid_side_mask,
            "raw": raw_measurement,
            "valid": valid_measurement,
            "valid_fraction_of_raw": float(valid_fraction),
        }

    left_mean = side_measurements["image_left"]["valid"]["mean_hu"]
    right_mean = side_measurements["image_right"]["valid"]["mean_hu"]
    raw_left_mean = side_measurements["image_left"]["raw"]["mean_hu"]
    raw_right_mean = side_measurements["image_right"]["raw"]["mean_hu"]
    left_minus_right = difference(left_mean, right_mean)
    raw_left_minus_right = difference(raw_left_mean, raw_right_mean)
    absolute_difference = "" if left_minus_right == "" else float(abs(left_minus_right))

    rows = []
    for side in IMAGE_SIDES:
        comparison_side = "image_right" if side == "image_left" else "image_left"
        measurement = side_measurements[side]
        comparison = side_measurements[comparison_side]
        rows.append(
            {
                "scan": scan_name,
                "region": region_name,
                "level": region_level(region_name),
                "slice_index": slice_index,
                "side": side,
                "comparison_side": comparison_side,
                "raw_pixel_count": measurement["raw"]["pixel_count"],
                "raw_mean_hu": measurement["raw"]["mean_hu"],
                "raw_median_hu": measurement["raw"]["median_hu"],
                "raw_std_hu": measurement["raw"]["std_hu"],
                "pixel_count": measurement["valid"]["pixel_count"],
                "mean_hu": measurement["valid"]["mean_hu"],
                "median_hu": measurement["valid"]["median_hu"],
                "std_hu": measurement["valid"]["std_hu"],
                "comparison_mean_hu": comparison["valid"]["mean_hu"],
                "side_minus_comparison_hu": difference(
                    measurement["valid"]["mean_hu"],
                    comparison["valid"]["mean_hu"],
                ),
                "left_minus_right_hu": left_minus_right,
                "absolute_left_right_difference_hu": absolute_difference,
                "raw_left_minus_right_hu": raw_left_minus_right,
                "valid_fraction_of_raw": measurement["valid_fraction_of_raw"],
                "region_source": ATLAS_MAPPING_METHOD,
                "region_validated": False,
                "measurement_note": "atlas_region_hu_asymmetry_not_clinical_aspects_score",
            }
        )
    return rows


def run_atlas_region_measurements(
    scans_dir,
    selection_csv,
    atlas_dir,
    output_dir,
    age_group,
    scan_names,
    config=None,
    write_overlays=False,
):
    config = config or SelectorConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    atlas_arrays = atlas_level_arrays(atlas_dir, age_group)
    selection_rows = selected_rows(read_selection_rows(selection_csv), scan_names)
    measurement_rows = []
    summary_rows = []

    for selection_row in selection_rows:
        scan_name = selection_row["scan"]
        print(f"\n=== {scan_name} ===")
        scan_hu_volume, _, _ = load_scan(scans_dir / scan_name)
        slice_by_level = {
            "ganglionic": int(selection_row["ganglionic_anchor"]),
            "supraganglionic": int(selection_row["supraganglionic_slice"]),
        }
        mapped_label_by_level = {}
        patient_slice_by_level = {}
        brain_mask_by_level = {}

        for level, slice_index in slice_by_level.items():
            atlas_image, atlas_label = atlas_arrays[level]
            patient_slice = scan_hu_volume[slice_index]
            brain_mask = compute_slice_masks(patient_slice, config)["brain_mask"]
            mapped_label = map_atlas_label_to_patient(atlas_image, atlas_label, brain_mask)
            mapped_label_by_level[level] = mapped_label
            patient_slice_by_level[level] = patient_slice
            brain_mask_by_level[level] = brain_mask

        scan_rows = []
        for region_name in ASPECTS_REGIONS:
            level = region_level(region_name)
            slice_index = slice_by_level[level]
            patient_slice = patient_slice_by_level[level]
            mapped_label = mapped_label_by_level[level]
            brain_mask = brain_mask_by_level[level]
            scan_rows.extend(
                comparison_rows(
                    scan_name,
                    region_name,
                    slice_index,
                    patient_slice,
                    mapped_label,
                    brain_mask,
                    config,
                )
            )

        measurement_rows.extend(scan_rows)
        empty_regions = sorted(
            set(row["region"] for row in scan_rows if row["raw_pixel_count"] == 0)
        )
        differences = [
            row["absolute_left_right_difference_hu"]
            for row in scan_rows
            if row["side"] == "image_left" and row["absolute_left_right_difference_hu"] != ""
        ]
        summary_rows.append(
            {
                "scan": scan_name,
                "age_group": age_group,
                "ganglionic_anchor": selection_row["ganglionic_anchor"],
                "supraganglionic_slice": selection_row["supraganglionic_slice"],
                "measured_region_rows": len(scan_rows),
                "empty_regions": ";".join(empty_regions),
                "max_absolute_left_right_difference_hu": "" if not differences else float(max(differences)),
                "region_source": ATLAS_MAPPING_METHOD,
                "region_validated": False,
                "measurement_note": "atlas_region_hu_asymmetry_not_clinical_aspects_score",
            }
        )

        if write_overlays:
            write_overlay(
                output_dir / f"{scan_name}_aspects_atlas_overlay.png",
                scan_name,
                slice_by_level["ganglionic"],
                slice_by_level["supraganglionic"],
                patient_slice_by_level["ganglionic"],
                patient_slice_by_level["supraganglionic"],
                mapped_label_by_level["ganglionic"],
                mapped_label_by_level["supraganglionic"],
                config,
            )

        print("Measured atlas region rows:", len(scan_rows))

    write_csv(output_dir / "aspects_atlas_region_measurements.csv", measurement_rows)
    write_csv(output_dir / "aspects_atlas_region_summary.csv", summary_rows)
    with (output_dir / "aspects_atlas_region_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(
            {
                "atlas_dir": str(atlas_dir),
                "selection_csv": str(selection_csv),
                "age_group": age_group,
                "mapping_method": ATLAS_MAPPING_METHOD,
                "source": ATLAS_SOURCE_NAME,
                "source_authors": ATLAS_SOURCE_AUTHORS,
                "source_license": ATLAS_SOURCE_LICENSE,
                "source_url": ATLAS_SOURCE_URL,
                "source_label": ATLAS_SOURCE_LABEL,
                "region_valid_min_hu": config.region_valid_min_hu,
                "region_valid_max_hu": config.region_valid_max_hu,
                "min_region_valid_fraction": config.min_region_valid_fraction,
            },
            config_file,
            indent=2,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Measure mapped ASPECTS region HU")
    parser.add_argument("--scan", action="append", default=[], help="scan name to process")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_atlas_region_measurements(
        scans_dir=DEFAULT_SCANS_DIR,
        selection_csv=DEFAULT_SELECTION_CSV,
        atlas_dir=DEFAULT_ATLAS_DIR,
        output_dir=DEFAULT_ATLAS_REGION_OUTPUT_DIR,
        age_group=ATLAS_AGE_GROUP,
        scan_names=args.scan,
        config=SelectorConfig(),
        write_overlays=False,
    )
