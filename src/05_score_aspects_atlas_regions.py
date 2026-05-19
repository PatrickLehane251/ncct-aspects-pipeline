from __future__ import annotations

import csv
import json

from aspects_selector.aspects_regions import ASPECTS_REGIONS, IMAGE_SIDES
from aspects_selector.config import PROJECT_ROOT
from aspects_selector.utils import write_csv


DEFAULT_MEASUREMENTS_CSV = (
    PROJECT_ROOT / "outputs" / "aspects_atlas_regions" / "aspects_atlas_region_measurements.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "aspects_atlas_scores"
DEFAULT_HU_THRESHOLD = 3.0
DEFAULT_MIN_PIXEL_COUNT = 30


def read_rows(path):
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        return list(csv.DictReader(csv_file))


def parse_float(value):
    if value == "" or value is None:
        return None
    return float(value)


def score_region_row(row, hypodensity_threshold_hu, min_pixel_count):
    hu_difference = parse_float(row["side_minus_comparison_hu"])
    pixel_count = int(row["pixel_count"])

    if hu_difference is None:
        return "uncertain", 0, "missing_hu_comparison"
    if pixel_count < min_pixel_count:
        return "uncertain", 0, "low_pixel_count"
    if hu_difference <= -hypodensity_threshold_hu:
        return "deduct", 1, "side_hypoattenuating_vs_opposite"
    return "normal", 0, "no_threshold_hypoattenuation"


def score_measurements(rows, hypodensity_threshold_hu, min_pixel_count):
    region_score_rows = []
    scan_side_state = {}

    for row in rows:
        status, deduction, reason = score_region_row(row, hypodensity_threshold_hu, min_pixel_count)
        scan = row["scan"]
        side = row["side"]
        key = (scan, side)
        if key not in scan_side_state:
            scan_side_state[key] = {
                "scan": scan,
                "side": side,
                "deducted_regions": [],
                "uncertain_regions": [],
                "region_rows": 0,
                "regions_seen": set(),
            }

        state = scan_side_state[key]
        state["region_rows"] += 1
        state["regions_seen"].add(row["region"])
        if status == "deduct":
            state["deducted_regions"].append(row["region"])
        elif status == "uncertain":
            state["uncertain_regions"].append(row["region"])

        region_score_rows.append(
            {
                "scan": scan,
                "side": side,
                "region": row["region"],
                "level": row["level"],
                "slice_index": row["slice_index"],
                "mean_hu": row["mean_hu"],
                "comparison_side": row["comparison_side"],
                "comparison_mean_hu": row["comparison_mean_hu"],
                "side_minus_comparison_hu": row["side_minus_comparison_hu"],
                "hypodensity_threshold_hu": hypodensity_threshold_hu,
                "min_pixel_count": min_pixel_count,
                "pixel_count": row["pixel_count"],
                "deduction_status": status,
                "deduction": deduction,
                "deduction_reason": reason,
                "region_source": row["region_source"],
                "region_validated": False,
                "scoring_note": "provisional_atlas_hu_asymmetry_not_clinical_aspects_score",
            }
        )

    scan_score_rows = []
    for scan, side in sorted(scan_side_state):
        state = scan_side_state[(scan, side)]
        missing_regions = [region for region in ASPECTS_REGIONS if region not in state["regions_seen"]]
        deducted_regions = sorted(set(state["deducted_regions"]), key=ASPECTS_REGIONS.index)
        uncertain_regions = sorted(set(state["uncertain_regions"] + missing_regions), key=ASPECTS_REGIONS.index)
        deduction_count = len(deducted_regions)
        provisional_score = 10 - deduction_count
        if missing_regions:
            score_status = "incomplete"
        elif uncertain_regions:
            score_status = "provisional_with_uncertain_regions"
        else:
            score_status = "provisional_complete"

        scan_score_rows.append(
            {
                "scan": scan,
                "side": side,
                "provisional_aspects_score": provisional_score,
                "deduction_count": deduction_count,
                "deducted_regions": ";".join(deducted_regions),
                "uncertain_regions": ";".join(uncertain_regions),
                "score_status": score_status,
                "hypodensity_threshold_hu": hypodensity_threshold_hu,
                "min_pixel_count": min_pixel_count,
                "region_source": "ASPECTS-281_bbox_scaled_to_brain_mask",
                "score_validated": False,
                "scoring_note": "scores_both_image_sides_not_clinical_aspects_score",
            }
        )

    case_score_rows = summarise_cases(scan_score_rows)
    return region_score_rows, scan_score_rows, case_score_rows


def summarise_cases(scan_score_rows):
    by_scan = {}
    for row in scan_score_rows:
        by_scan.setdefault(row["scan"], {})[row["side"]] = row

    case_rows = []
    for scan in sorted(by_scan):
        side_rows = by_scan[scan]
        left = side_rows.get("image_left")
        right = side_rows.get("image_right")
        if left is None or right is None:
            case_rows.append(
                {
                    "scan": scan,
                    "image_left_score": "" if left is None else left["provisional_aspects_score"],
                    "image_right_score": "" if right is None else right["provisional_aspects_score"],
                    "lower_scoring_side": "",
                    "lower_score": "",
                    "score_difference_between_sides": "",
                    "status": "incomplete_side_scores",
                    "note": "research_heuristic_not_clinical_aspects_score",
                }
            )
            continue

        left_score = int(left["provisional_aspects_score"])
        right_score = int(right["provisional_aspects_score"])
        if left_score < right_score:
            lower_side = "image_left"
            lower_score = left_score
        elif right_score < left_score:
            lower_side = "image_right"
            lower_score = right_score
        else:
            lower_side = "tie"
            lower_score = left_score

        statuses = {left["score_status"], right["score_status"]}
        if "incomplete" in statuses:
            status = "incomplete"
        elif any(status == "provisional_with_uncertain_regions" for status in statuses):
            status = "provisional_with_uncertain_regions"
        else:
            status = "provisional_complete"

        case_rows.append(
            {
                "scan": scan,
                "image_left_score": left_score,
                "image_right_score": right_score,
                "lower_scoring_side": lower_side,
                "lower_score": lower_score,
                "score_difference_between_sides": abs(left_score - right_score),
                "image_left_deducted_regions": left["deducted_regions"],
                "image_right_deducted_regions": right["deducted_regions"],
                "image_left_uncertain_regions": left["uncertain_regions"],
                "image_right_uncertain_regions": right["uncertain_regions"],
                "status": status,
                "note": "research_heuristic_not_clinical_aspects_score",
            }
        )
    return case_rows


def run_scoring(measurements_csv, output_dir, hypodensity_threshold_hu, min_pixel_count):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(measurements_csv)
    region_score_rows, scan_score_rows, case_score_rows = score_measurements(
        rows,
        hypodensity_threshold_hu=hypodensity_threshold_hu,
        min_pixel_count=min_pixel_count,
    )
    write_csv(output_dir / "aspects_atlas_region_scores.csv", region_score_rows)
    write_csv(output_dir / "aspects_atlas_scan_scores.csv", scan_score_rows)
    write_csv(output_dir / "aspects_atlas_case_scores.csv", case_score_rows)
    with (output_dir / "aspects_atlas_score_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(
            {
                "measurements_csv": str(measurements_csv),
                "hypodensity_threshold_hu": hypodensity_threshold_hu,
                "min_pixel_count": min_pixel_count,
                "score_rule": "deduct_one_point_when_side_minus_comparison_hu_is_less_than_or_equal_to_negative_threshold",
                "score_validated": False,
                "scoring_note": "research_heuristic_not_clinical_aspects_score",
            },
            config_file,
            indent=2,
        )


if __name__ == "__main__":
    run_scoring(
        measurements_csv=DEFAULT_MEASUREMENTS_CSV,
        output_dir=DEFAULT_OUTPUT_DIR,
        hypodensity_threshold_hu=DEFAULT_HU_THRESHOLD,
        min_pixel_count=DEFAULT_MIN_PIXEL_COUNT,
    )
