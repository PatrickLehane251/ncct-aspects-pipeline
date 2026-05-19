from __future__ import annotations

import argparse
import csv
import gzip
import json
import struct
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aspects_selector.brain_mask import compute_slice_masks
from aspects_selector.config import DEFAULT_OUTPUT_DIR, DEFAULT_SCANS_DIR, PROJECT_ROOT, SelectorConfig
from aspects_selector.dicom_io import load_scan


DEFAULT_ATLAS_DIR = PROJECT_ROOT / "external" / "ASPECTS-281"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "aspects_atlas_mapping"
DEFAULT_SELECTION_CSV = DEFAULT_OUTPUT_DIR.parent / "slice_selection" / "selected_aspects_slices.csv"
ATLAS_AGE_GROUP = "50_69"
ATLAS_SOURCE_NAME = "ASPECTS-281"
ATLAS_SOURCE_AUTHORS = "Sun_Q_et_al"
ATLAS_SOURCE_LICENSE = "CC BY 4.0"
ATLAS_SOURCE_URL = "https://doi.org/10.6084/m9.figshare.26819290"
ATLAS_MAPPING_METHOD = "ASPECTS-281_bbox_scaled_to_brain_mask"
ATLAS_SOURCE_LABEL = f"{ATLAS_SOURCE_AUTHORS}_{ATLAS_SOURCE_NAME}_figshare_CC_BY_4_0"

REGION_NAMES = {
    1: "C",
    2: "L",
    3: "IC",
    4: "I",
    5: "M1",
    6: "M2",
    7: "M3",
    8: "M4",
    9: "M5",
    10: "M6",
}


def read_nifti_gz(path):
    with gzip.open(path, "rb") as nifti_file:
        data = nifti_file.read()

    header = data[:348]
    endian = "<" if struct.unpack("<I", header[:4])[0] == 348 else ">"
    dimensions = struct.unpack(endian + "8h", header[40:56])
    data_type_code = struct.unpack(endian + "h", header[70:72])[0]
    voxel_offset = int(struct.unpack(endian + "f", header[108:112])[0])

    shape = tuple(int(value) for value in dimensions[1 : 1 + dimensions[0]])
    dtype_map = {
        2: np.uint8,
        4: np.int16,
        8: np.int32,
        16: np.float32,
        64: np.float64,
        512: np.uint16,
    }
    dtype = np.dtype(dtype_map[data_type_code]).newbyteorder(endian)
    array = np.frombuffer(data, dtype=dtype, count=int(np.prod(shape)), offset=voxel_offset).copy()
    return np.squeeze(array.reshape(shape, order="F"))


def read_selection_rows(selection_csv):
    with selection_csv.open("r", newline="", encoding="utf-8-sig") as csv_file:
        return list(csv.DictReader(csv_file))


def selected_rows(selection_rows, scan_names):
    if not scan_names:
        return selection_rows
    wanted = set(scan_names)
    return [row for row in selection_rows if row["scan"] in wanted]


def mask_bounds(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        height, width = mask.shape
        return 0, width - 1, 0, height - 1
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def resize_nearest(array, target_height, target_width):
    source_height, source_width = array.shape
    y_indices = np.clip(
        np.round(np.linspace(0, source_height - 1, target_height)).astype(int),
        0,
        source_height - 1,
    )
    x_indices = np.clip(
        np.round(np.linspace(0, source_width - 1, target_width)).astype(int),
        0,
        source_width - 1,
    )
    return array[np.ix_(y_indices, x_indices)]


def map_atlas_label_to_patient(atlas_image, atlas_label, patient_brain_mask):
    atlas_mask = atlas_image > 0
    atlas_x_min, atlas_x_max, atlas_y_min, atlas_y_max = mask_bounds(atlas_mask)
    patient_x_min, patient_x_max, patient_y_min, patient_y_max = mask_bounds(patient_brain_mask)

    atlas_crop = atlas_label[atlas_y_min : atlas_y_max + 1, atlas_x_min : atlas_x_max + 1]
    target_height = max(1, patient_y_max - patient_y_min + 1)
    target_width = max(1, patient_x_max - patient_x_min + 1)
    resized = resize_nearest(atlas_crop, target_height, target_width)

    mapped = np.zeros_like(patient_brain_mask, dtype=np.uint8)
    mapped[patient_y_min : patient_y_max + 1, patient_x_min : patient_x_max + 1] = resized
    mapped[~patient_brain_mask] = 0
    return mapped


def level_paths(atlas_dir, level, age_group):
    return (
        atlas_dir / f"{level}_image_{age_group}.nii.gz",
        atlas_dir / f"{level}_label_{age_group}.nii.gz",
    )


def orient_atlas_for_patient(array):
    return array.T


def write_overlay(path, scan_name, bgl_slice, sgl_slice, bgl_image, sgl_image, bgl_label, sgl_label, config):
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    panels = [
        ("BGL", bgl_slice, bgl_image, bgl_label),
        ("SGL", sgl_slice, sgl_image, sgl_label),
    ]
    cmap = plt.get_cmap("tab10", 11)

    for axis, (title, slice_index, image, label) in zip(axes, panels):
        axis.imshow(image, cmap="gray", vmin=config.brain_window_min, vmax=config.brain_window_max)
        masked = np.ma.masked_where(label == 0, label)
        axis.imshow(masked, cmap=cmap, alpha=0.38, vmin=0, vmax=10)
        for value in sorted(int(region) for region in np.unique(label) if region != 0):
            ys, xs = np.where(label == value)
            if len(xs) == 0:
                continue
            axis.text(
                float(np.mean(xs)),
                float(np.mean(ys)),
                REGION_NAMES.get(value, str(value)),
                color="white",
                fontsize=8,
                ha="center",
                va="center",
            )
        axis.set_title(f"{title} slice {slice_index}")
        axis.axis("off")

    figure.suptitle(f"{scan_name}: ASPECTS-281 atlas bbox mapping")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_summary(path, rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_mapping(scans_dir, selection_csv, atlas_dir, output_dir, age_group, scan_names, config=None):
    config = config or SelectorConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    bgl_atlas_image, bgl_atlas_label = [
        orient_atlas_for_patient(read_nifti_gz(path))
        for path in level_paths(atlas_dir, "BGL", age_group)
    ]
    sgl_atlas_image, sgl_atlas_label = [
        orient_atlas_for_patient(read_nifti_gz(path))
        for path in level_paths(atlas_dir, "SGL", age_group)
    ]

    summary_rows = []
    for selection_row in selected_rows(read_selection_rows(selection_csv), scan_names):
        scan_name = selection_row["scan"]
        print(f"\n=== {scan_name} ===")
        scan_hu_volume, _, _ = load_scan(scans_dir / scan_name)
        bgl_slice = int(selection_row["ganglionic_anchor"])
        sgl_slice = int(selection_row["supraganglionic_slice"])

        bgl_patient = scan_hu_volume[bgl_slice]
        sgl_patient = scan_hu_volume[sgl_slice]
        bgl_brain_mask = compute_slice_masks(bgl_patient, config)["brain_mask"]
        sgl_brain_mask = compute_slice_masks(sgl_patient, config)["brain_mask"]

        bgl_mapped_label = map_atlas_label_to_patient(bgl_atlas_image, bgl_atlas_label, bgl_brain_mask)
        sgl_mapped_label = map_atlas_label_to_patient(sgl_atlas_image, sgl_atlas_label, sgl_brain_mask)

        write_overlay(
            output_dir / f"{scan_name}_aspects_atlas_overlay.png",
            scan_name,
            bgl_slice,
            sgl_slice,
            bgl_patient,
            sgl_patient,
            bgl_mapped_label,
            sgl_mapped_label,
            config,
        )
        summary_rows.append(
            {
                "scan": scan_name,
                "age_group": age_group,
                "ganglionic_anchor": bgl_slice,
                "supraganglionic_slice": sgl_slice,
                "mapping_method": ATLAS_MAPPING_METHOD,
                "source": ATLAS_SOURCE_LABEL,
            }
        )
        print("Wrote overlay")

    write_summary(output_dir / "atlas_mapping_summary.csv", summary_rows)
    with (output_dir / "atlas_mapping_config.json").open("w", encoding="utf-8") as config_file:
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
            },
            config_file,
            indent=2,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Map ASPECTS atlas regions")
    parser.add_argument("--scan", action="append", default=[], help="scan name to process")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_mapping(
        scans_dir=DEFAULT_SCANS_DIR,
        selection_csv=DEFAULT_SELECTION_CSV,
        atlas_dir=DEFAULT_ATLAS_DIR,
        output_dir=DEFAULT_OUTPUT_DIR,
        age_group=ATLAS_AGE_GROUP,
        scan_names=args.scan,
    )
