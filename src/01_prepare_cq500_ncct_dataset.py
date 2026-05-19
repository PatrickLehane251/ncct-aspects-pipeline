from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pydicom


RAW_DIR = Path("data/raw_ct")
OUTPUT_CSV = Path("outputs/dataset_preparation/selected_cq500_series.csv")
TARGET_THICKNESS_MM = 5.0
THICKNESS_TOLERANCE_MM = 0.3


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def looks_like_contrast(description):
    text = (description or "").upper()
    if "PRE" in text and "CONTRAST" in text:
        return False
    markers = ["+C", "POST CONTRAST", "CONTRAST", "ENHANC", "ANGIO", "CTA", " IV "]
    return any(marker in text for marker in markers)


def kernel_score(kernel):
    text = (kernel or "").upper()
    if any(marker in text for marker in ["STANDARD", "STD", "STND"]):
        return 2
    if any(marker in text for marker in ["BRAIN", "SOFT", "SA"]):
        return 1
    return 0


def collect_series(raw_dir):
    series_folders = defaultdict(list)
    for path in sorted(raw_dir.rglob("*.dcm")):
        series_folders[path.parent].append(path)

    rows = []
    for folder, files in series_folders.items():
        try:
            header = pydicom.dcmread(files[0], stop_before_pixels=True)
        except Exception:
            continue

        patient_id = str(getattr(header, "PatientID", "") or folder.parent.name)
        series_uid = str(getattr(header, "SeriesInstanceUID", "") or folder)
        description = str(getattr(header, "SeriesDescription", "") or folder.name)
        thickness = safe_float(getattr(header, "SliceThickness", None))
        kernel = str(getattr(header, "ConvolutionKernel", "") or "")
        rows.append(
            {
                "patient_id": patient_id,
                "series_uid": series_uid,
                "source_dir": str(folder),
                "slice_count": len(files),
                "description": description,
                "thickness": thickness,
                "kernel": kernel,
                "approx_5mm": thickness is not None
                and abs(thickness - TARGET_THICKNESS_MM) <= THICKNESS_TOLERANCE_MM,
                "noncontrast": not looks_like_contrast(description),
                "kernel_score": kernel_score(kernel),
                "selected": 0,
                "exclusion_reason": "",
            }
        )
    return rows


def rank_series(row):
    return (
        row["approx_5mm"],
        row["noncontrast"],
        row["kernel_score"],
        row["slice_count"],
    )


def select_best_series(rows):
    by_patient = defaultdict(list)
    for row in rows:
        by_patient[row["patient_id"]].append(row)

    selected = {}
    for patient_id, patient_rows in by_patient.items():
        best = max(patient_rows, key=rank_series)

        if not best["approx_5mm"]:
            best["exclusion_reason"] = "no_approx_5mm_series"
        elif not best["noncontrast"]:
            best["exclusion_reason"] = "contrast_series"
        elif best["kernel_score"] < 2:
            best["exclusion_reason"] = "non_standard_kernel"
        else:
            best["selected"] = 1
            selected[patient_id] = best

        for row in patient_rows:
            if row is not best:
                row["exclusion_reason"] = "not_best_ranked_series"

    return selected


def write_screening_csv(rows, output_csv):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "patient_id",
        "selected",
        "exclusion_reason",
        "series_uid",
        "source_dir",
        "slice_count",
        "description",
        "thickness",
        "kernel",
        "approx_5mm",
        "noncontrast",
        "kernel_score",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["patient_id"], -item["selected"])):
            writer.writerow({field: row[field] for field in fields})


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw DICOM folder not found: {RAW_DIR}")

    rows = collect_series(RAW_DIR)
    selected = select_best_series(rows)
    write_screening_csv(rows, OUTPUT_CSV)

    print(f"Series found: {len(rows)}")
    print(f"Selected patients: {len(selected)}")
    print(f"Output CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
