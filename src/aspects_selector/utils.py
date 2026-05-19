from __future__ import annotations

import csv

import numpy as np


def split_into_contiguous_runs(indices):
    indices = np.array(indices, dtype=int)
    if len(indices) == 0:
        return []

    split_points = np.where(np.diff(indices) != 1)[0] + 1
    return [run for run in np.split(indices, split_points) if len(run) > 0]


def choose_largest_contiguous_run(indices, scores_by_index):
    runs = split_into_contiguous_runs(indices)
    if not runs:
        return np.array([], dtype=int)

    return max(
        runs,
        key=lambda run: (len(run), float(np.sum(scores_by_index[run]))),
    )


def clamp_index(index, n_slices):
    return max(0, min(n_slices - 1, int(index)))


def normalise(values):
    values = np.array(values, dtype=np.float32)
    if len(values) == 0:
        return values

    min_value = float(values.min())
    max_value = float(values.max())
    if max_value == min_value:
        return np.zeros_like(values)

    return (values - min_value) / (max_value - min_value)


def write_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

