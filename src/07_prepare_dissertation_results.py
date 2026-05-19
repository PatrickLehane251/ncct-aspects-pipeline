from __future__ import annotations

import csv
from collections import Counter, defaultdict

from aspects_selector.aspects_regions import ASPECTS_REGIONS
from aspects_selector.config import PROJECT_ROOT
from aspects_selector.utils import write_csv


DEFAULT_SELECTION_CSV = PROJECT_ROOT / "outputs" / "slice_selection" / "selected_aspects_slices.csv"
DEFAULT_CASE_SCORES_CSV = PROJECT_ROOT / "outputs" / "aspects_atlas_scores" / "aspects_atlas_case_scores.csv"
DEFAULT_REGION_SCORES_CSV = PROJECT_ROOT / "outputs" / "aspects_atlas_scores" / "aspects_atlas_region_scores.csv"
DEFAULT_REGION_SUMMARY_CSV = (
    PROJECT_ROOT / "outputs" / "aspects_atlas_regions" / "aspects_atlas_region_summary.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dissertation_results"
REVIEW_LIMIT = 40


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        return list(csv.DictReader(csv_file))


def int_value(value, default=0):
    if value == "" or value is None:
        return default
    return int(float(value))


def percent(count, total):
    if total == 0:
        return 0.0
    return round(100.0 * count / total, 1)


def processing_yield_rows(selection_rows, case_rows, region_summary_rows):
    low_score_cases = [row for row in case_rows if int_value(row["lower_score"]) <= 5]
    uncertain_cases = [row for row in case_rows if row["status"] != "provisional_complete"]

    return [
        {"metric": "selected_slice_rows", "value": len(selection_rows)},
        {"metric": "atlas_case_score_rows", "value": len(case_rows)},
        {"metric": "atlas_region_summary_rows", "value": len(region_summary_rows)},
        {"metric": "provisional_lower_score_le_5_cases", "value": len(low_score_cases)},
        {"metric": "cases_with_uncertain_score_status", "value": len(uncertain_cases)},
    ]


def score_distribution_rows(case_rows):
    total = len(case_rows)
    counts = Counter(int_value(row["lower_score"]) for row in case_rows)
    return [
        {"lower_score": score, "case_count": counts[score], "percent": percent(counts[score], total)}
        for score in range(0, 11)
        if counts[score] > 0
    ]


def region_deduction_frequency_rows(region_score_rows):
    by_region = defaultdict(lambda: {"rows": 0, "deduct": 0, "uncertain": 0})
    for row in region_score_rows:
        region = row["region"]
        by_region[region]["rows"] += 1
        if row["deduction_status"] == "deduct":
            by_region[region]["deduct"] += 1
        elif row["deduction_status"] == "uncertain":
            by_region[region]["uncertain"] += 1

    output_rows = []
    for region in ASPECTS_REGIONS:
        counts = by_region[region]
        output_rows.append(
            {
                "region": region,
                "side_region_rows": counts["rows"],
                "deduction_count": counts["deduct"],
                "deduction_percent": percent(counts["deduct"], counts["rows"]),
                "uncertain_count": counts["uncertain"],
                "uncertain_percent": percent(counts["uncertain"], counts["rows"]),
            }
        )
    return output_rows


def low_score_candidate_rows(case_rows, selection_by_scan, limit):
    sorted_rows = sorted(
        case_rows,
        key=lambda row: (
            int_value(row["lower_score"]),
            -int_value(row["score_difference_between_sides"]),
            row["scan"],
        ),
    )
    rows = []
    for row in sorted_rows[:limit]:
        selection = selection_by_scan.get(row["scan"], {})
        rows.append(
            {
                "scan": row["scan"],
                "ganglionic_anchor": selection.get("ganglionic_anchor", ""),
                "supraganglionic_slice": selection.get("supraganglionic_slice", ""),
                "image_left_score": row["image_left_score"],
                "image_right_score": row["image_right_score"],
                "lower_scoring_side": row["lower_scoring_side"],
                "lower_score": row["lower_score"],
                "score_difference_between_sides": row["score_difference_between_sides"],
                "image_left_deducted_regions": row["image_left_deducted_regions"],
                "image_right_deducted_regions": row["image_right_deducted_regions"],
                "atlas_overlay_png": f"outputs/aspects_atlas_mapping/{row['scan']}_aspects_atlas_overlay.png",
            }
        )
    return rows


def write_markdown_summary(path, yield_rows, score_rows):
    yield_by_metric = {row["metric"]: row["value"] for row in yield_rows}
    lines = [
        "# Results Summary",
        "",
        "These are pipeline output summaries, not diagnostic accuracy results.",
        "",
        "## Processing Yield",
        "",
    ]
    for row in yield_rows:
        lines.append(f"- {row['metric']}: {row['value']}")

    lines.extend(["", "## Lower-Score Distribution", ""])
    for row in score_rows:
        lines.append(f"- ASPECTS {row['lower_score']}: {row['case_count']} cases ({row['percent']}%)")

    lines.extend(
        [
            "",
            "## Results Wording",
            "",
            f"The pipeline produced provisional atlas ASPECTS-style case summaries for {yield_by_metric.get('atlas_case_score_rows', 0)} scans.",
            "Report these as exploratory HU-asymmetry outputs.",
            "Use `low_score_review_candidates.csv` only to help choose example figures.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_results(selection_csv, case_scores_csv, region_scores_csv, region_summary_csv, output_dir, review_limit):
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_rows = read_csv(selection_csv)
    case_rows = read_csv(case_scores_csv)
    region_score_rows = read_csv(region_scores_csv)
    region_summary_rows = read_csv(region_summary_csv)
    selection_by_scan = {row["scan"]: row for row in selection_rows}

    yield_rows = processing_yield_rows(selection_rows, case_rows, region_summary_rows)
    score_rows = score_distribution_rows(case_rows)
    region_frequency_rows = region_deduction_frequency_rows(region_score_rows)
    candidate_rows = low_score_candidate_rows(case_rows, selection_by_scan, review_limit)

    write_csv(output_dir / "processing_yield.csv", yield_rows)
    write_csv(output_dir / "provisional_score_distribution.csv", score_rows)
    write_csv(output_dir / "region_deduction_frequency.csv", region_frequency_rows)
    write_csv(output_dir / "low_score_review_candidates.csv", candidate_rows)
    write_markdown_summary(output_dir / "results_summary.md", yield_rows, score_rows)


if __name__ == "__main__":
    run_results(
        selection_csv=DEFAULT_SELECTION_CSV,
        case_scores_csv=DEFAULT_CASE_SCORES_CSV,
        region_scores_csv=DEFAULT_REGION_SCORES_CSV,
        region_summary_csv=DEFAULT_REGION_SUMMARY_CSV,
        output_dir=DEFAULT_OUTPUT_DIR,
        review_limit=REVIEW_LIMIT,
    )
