from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom


def get_anatomical_sort_key(dicom_slice):
    image_position = getattr(dicom_slice, "ImagePositionPatient", None)
    if image_position is not None and len(image_position) >= 3:
        return float(image_position[2])

    instance_number = getattr(dicom_slice, "InstanceNumber", None)
    if instance_number is not None:
        return float(instance_number)

    return 0.0


def read_image_datasets(scan_dir: Path):
    dicom_files = sorted(scan_dir.glob("*.dcm"))
    if not dicom_files:
        raise FileNotFoundError(f"No .dcm files found in {scan_dir.resolve()}")

    image_slices = []
    for file_path in dicom_files:
        try:
            dicom_slice = pydicom.dcmread(file_path)
        except Exception:
            continue

        has_image_data = (
            hasattr(dicom_slice, "PixelData")
            and hasattr(dicom_slice, "Rows")
            and hasattr(dicom_slice, "Columns")
        )
        if has_image_data:
            image_slices.append(dicom_slice)

    if not image_slices:
        raise RuntimeError(f"No valid image slices were loaded from {scan_dir}")

    image_slices.sort(key=get_anatomical_sort_key)
    return image_slices


def dicom_slice_to_hu(dicom_slice):
    raw_pixels = dicom_slice.pixel_array.astype(np.float32)
    slope = float(getattr(dicom_slice, "RescaleSlope", 1.0))
    intercept = float(getattr(dicom_slice, "RescaleIntercept", 0.0))
    return raw_pixels * slope + intercept


def _format_sequence(value):
    if value is None:
        return ""

    try:
        return ";".join(str(float(item)) for item in value)
    except TypeError:
        return str(value)


def _safe_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_scan_metadata(scan_dir: Path, image_slices, scan_hu_volume, z_positions):
    z_differences = np.diff(z_positions) if len(z_positions) > 1 else np.array([], dtype=np.float32)
    positive_z_differences = np.abs(z_differences)
    first_slice = image_slices[0]
    pixel_spacing = getattr(first_slice, "PixelSpacing", None)
    slice_thickness = _safe_float(getattr(first_slice, "SliceThickness", None), "")
    spacing_min = float(positive_z_differences.min()) if len(positive_z_differences) else ""
    spacing_median = float(np.median(positive_z_differences)) if len(positive_z_differences) else ""
    spacing_max = float(positive_z_differences.max()) if len(positive_z_differences) else ""
    metadata_notes = []

    if len(image_slices) < 10:
        metadata_notes.append("few_slices")
    if len(positive_z_differences) and spacing_max - spacing_min > 0.25:
        metadata_notes.append("irregular_z_spacing")
    if slice_thickness != "" and slice_thickness > 7.5:
        metadata_notes.append("thick_slices")

    return {
        "scan": scan_dir.name,
        "slice_count": len(image_slices),
        "rows": int(scan_hu_volume.shape[1]),
        "columns": int(scan_hu_volume.shape[2]),
        "z_start": float(z_positions[0]),
        "z_end": float(z_positions[-1]),
        "z_spacing_min": spacing_min,
        "z_spacing_median": spacing_median,
        "z_spacing_max": spacing_max,
        "slice_thickness": slice_thickness,
        "pixel_spacing": _format_sequence(pixel_spacing),
        "image_orientation_patient": _format_sequence(getattr(first_slice, "ImageOrientationPatient", None)),
        "hu_min": float(np.min(scan_hu_volume)),
        "hu_p01": float(np.percentile(scan_hu_volume, 1)),
        "hu_p99": float(np.percentile(scan_hu_volume, 99)),
        "hu_max": float(np.max(scan_hu_volume)),
        "metadata_notes": ";".join(metadata_notes),
    }


def load_scan(scan_dir: Path):
    image_slices = read_image_datasets(scan_dir)
    scan_hu_volume = np.stack([dicom_slice_to_hu(dicom_slice) for dicom_slice in image_slices])

    z_positions = []
    for fallback_index, dicom_slice in enumerate(image_slices):
        image_position = getattr(dicom_slice, "ImagePositionPatient", None)
        if image_position is not None and len(image_position) >= 3:
            z_positions.append(float(image_position[2]))
        else:
            z_positions.append(float(fallback_index))

    z_positions = np.array(z_positions, dtype=np.float32)
    metadata = build_scan_metadata(scan_dir, image_slices, scan_hu_volume, z_positions)
    return scan_hu_volume, z_positions, metadata
