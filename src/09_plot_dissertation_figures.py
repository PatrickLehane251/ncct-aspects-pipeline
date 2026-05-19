from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "outputs" / "dissertation_results"
FIGURES_DIR = ROOT / "outputs" / "dissertation_figures"


def read_score_distribution() -> tuple[list[int], list[int], list[float]]:
    path = RESULTS_DIR / "provisional_score_distribution.csv"
    scores: list[int] = []
    counts: list[int] = []
    percents: list[float] = []

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            scores.append(int(row["lower_score"]))
            counts.append(int(row["case_count"]))
            percents.append(float(row["percent"]))

    return scores, counts, percents


def read_threshold_sensitivity() -> tuple[list[float], list[int], list[int], list[int]]:
    path = RESULTS_DIR / "threshold_sensitivity.csv"
    thresholds: list[float] = []
    score_le_5: list[int] = []
    score_le_7: list[int] = []
    score_10: list[int] = []

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            thresholds.append(float(row["hypodensity_threshold_hu"]))
            score_le_5.append(int(row["lower_score_le_5_count"]))
            score_le_7.append(int(row["lower_score_le_7_count"]))
            score_10.append(int(row["score_10_count"]))

    return thresholds, score_le_5, score_le_7, score_10


def read_region_deduction_frequency() -> tuple[list[str], list[float]]:
    path = RESULTS_DIR / "region_deduction_frequency.csv"
    regions: list[str] = []
    deduction_percents: list[float] = []

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            regions.append(row["region"])
            deduction_percents.append(float(row["deduction_percent"]))

    return regions, deduction_percents


def plot_score_distribution() -> Path:
    scores, counts, percents = read_score_distribution()
    output_path = FIGURES_DIR / "figure_2_lower_hu_asymmetry_score_distribution.png"

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    bars = ax.bar(scores, counts, color="#3B6EA8", edgecolor="#1F3349", linewidth=0.7)

    ax.set_title("Distribution of Lower HU-Asymmetry Scores", pad=12)
    ax.set_xlabel("Lower HU-asymmetry score")
    ax.set_ylabel("Number of cases")
    ax.set_xticks(scores)
    ax.set_ylim(0, max(counts) + 12)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)

    for bar, count, percent in zip(bars, counts, percents):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{count}\n({percent:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_region_deduction_frequency() -> Path:
    regions, deduction_percents = read_region_deduction_frequency()
    output_path = FIGURES_DIR / "figure_3_region_deduction_frequency.png"

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    bars = ax.bar(regions, deduction_percents, color="#4F6F8F", edgecolor="#26384A", linewidth=0.7)

    ax.set_title("Region-Level Provisional Deduction Frequency", pad=12)
    ax.set_xlabel("Mapped ASPECTS region")
    ax.set_ylabel("Deduction frequency (%)")
    ax.set_ylim(0, max(deduction_percents) + 4)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)

    for bar, percent in zip(bars, deduction_percents):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{percent:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_threshold_sensitivity() -> Path:
    thresholds, score_le_5, score_le_7, score_10 = read_threshold_sensitivity()
    output_path = FIGURES_DIR / "figure_4_threshold_sensitivity.png"

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    ax.plot(thresholds, score_le_5, marker="o", linewidth=2.2, label="Lower score <= 5")
    ax.plot(thresholds, score_le_7, marker="s", linewidth=2.2, label="Lower score <= 7")
    ax.plot(thresholds, score_10, marker="^", linewidth=2.2, label="Score = 10")

    ax.set_title("Sensitivity of Provisional Scores to HU Threshold", pad=12)
    ax.set_xlabel("HU deduction threshold")
    ax.set_ylabel("Number of cases")
    ax.set_xticks(thresholds)
    ax.set_xticklabels([f"{threshold:.0f} HU" for threshold in thresholds])
    ax.set_ylim(0, max(score_10) + 15)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))

    for series in (score_le_5, score_le_7, score_10):
        for threshold, value in zip(thresholds, series):
            ax.text(threshold, value + 2.0, str(value), ha="center", va="bottom", fontsize=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    output_paths = [
        plot_score_distribution(),
        plot_region_deduction_frequency(),
        plot_threshold_sensitivity(),
    ]
    for output_path in output_paths:
        print(output_path)


if __name__ == "__main__":
    main()
