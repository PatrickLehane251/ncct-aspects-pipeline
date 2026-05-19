from __future__ import annotations

import importlib.util
from pathlib import Path

from aspects_selector.config import PROJECT_ROOT
from aspects_selector.utils import write_csv


def load_script_module(filename, module_name):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scoring = load_script_module("05_score_aspects_atlas_regions.py", "_atlas_scoring")
read_rows = scoring.read_rows
score_measurements = scoring.score_measurements


DEFAULT_MEASUREMENTS_CSV = (
    PROJECT_ROOT / "outputs" / "aspects_atlas_regions" / "aspects_atlas_region_measurements.csv"
)
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "dissertation_results" / "threshold_sensitivity.csv"
THRESHOLDS = [2.0, 3.0, 4.0, 5.0]
MIN_PIXEL_COUNT = 30


def int_value(value, default=0):
    if value == "" or value is None:
        return default
    return int(float(value))


def mean(values):
    if not values:
        return ""
    return round(sum(values) / len(values), 2)


def percent(count, total):
    if total == 0:
        return 0.0
    return round(100.0 * count / total, 1)


def summarise_threshold(case_rows, threshold, min_pixel_count):
    rows = [row for row in case_rows if row["lower_score"] != ""]
    scores = [int_value(row["lower_score"]) for row in rows]
    low_5 = sum(score <= 5 for score in scores)
    low_7 = sum(score <= 7 for score in scores)
    uncertain = sum(row["status"] != "provisional_complete" for row in rows)
    output_row = {
        "hypodensity_threshold_hu": threshold,
        "min_pixel_count": min_pixel_count,
        "case_count": len(rows),
        "mean_lower_score": mean(scores),
        "lower_score_le_5_count": low_5,
        "lower_score_le_5_percent": percent(low_5, len(rows)),
        "lower_score_le_7_count": low_7,
        "lower_score_le_7_percent": percent(low_7, len(rows)),
        "uncertain_status_count": uncertain,
        "uncertain_status_percent": percent(uncertain, len(rows)),
        "note": "threshold_sensitivity_not_ground_truth_validation",
    }
    for score in range(0, 11):
        output_row[f"score_{score}_count"] = sum(item == score for item in scores)
    return output_row


def run_sensitivity(measurements_csv, output_csv, thresholds, min_pixel_count):
    measurements = read_rows(measurements_csv)
    output_rows = []

    for threshold in thresholds:
        _, _, case_rows = score_measurements(
            measurements,
            hypodensity_threshold_hu=threshold,
            min_pixel_count=min_pixel_count,
        )
        output_rows.append(summarise_threshold(case_rows, threshold, min_pixel_count))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_csv, output_rows)


if __name__ == "__main__":
    run_sensitivity(
        measurements_csv=DEFAULT_MEASUREMENTS_CSV,
        output_csv=DEFAULT_OUTPUT_CSV,
        thresholds=THRESHOLDS,
        min_pixel_count=MIN_PIXEL_COUNT,
    )
