from __future__ import annotations

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_selection(scan_name, scan_hu_volume, selection, output_dir, config):
    selected = set(selection["ganglionic_slices"] + selection["supraganglionic_slices"])
    anchor = selection["ganglionic_anchor"]
    retained = set(int(index) for index in selection["retained"])
    expanded = set(int(index) for index in selection["expanded"])
    n_slices = len(scan_hu_volume)
    columns = 6
    rows = int(np.ceil(n_slices / columns))

    figure, axes = plt.subplots(rows, columns, figsize=(18, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for slice_index in range(n_slices):
        axis = axes[slice_index]
        axis.imshow(
            scan_hu_volume[slice_index],
            cmap="gray",
            vmin=config.brain_window_min,
            vmax=config.brain_window_max,
        )

        tags = [str(slice_index)]
        if slice_index == anchor:
            tags.append("G anchor")
        elif slice_index in selection["ganglionic_slices"]:
            tags.append("G")
        if slice_index in selection["supraganglionic_slices"]:
            tags.append("S")
        if slice_index in retained:
            tags.append("R")
        elif slice_index in expanded:
            tags.append("margin")

        axis.set_title("\n".join(tags), fontsize=8)
        axis.axis("off")

        if slice_index == anchor:
            colour = "yellow"
            width = 3
        elif slice_index in selected:
            colour = "orange"
            width = 2.5
        elif slice_index in retained:
            colour = "lime"
            width = 1.5
        elif slice_index in expanded:
            colour = "cyan"
            width = 1
        else:
            colour = None
            width = 0

        if colour is not None:
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(colour)
                spine.set_linewidth(width)

    for axis in axes[n_slices:]:
        axis.axis("off")

    figure.suptitle(
        f"{scan_name}: selected ASPECTS candidate slices "
        f"(score={selection['score']:.3f})"
    )
    figure.tight_layout()
    figure.savefig(output_dir / f"{scan_name}_selected_slices.png", dpi=150)
    plt.close(figure)


def plot_feature_curves(scan_name, selection, output_dir):
    features = selection["features"]
    slice_indices = np.array([row["slice_index"] for row in features], dtype=int)
    area_fraction = np.array([row["area_fraction"] for row in features], dtype=np.float32)
    central_dark_fraction = np.array([row["central_dark_fraction"] for row in features], dtype=np.float32)
    csf_area = np.array([row["csf_area"] for row in features], dtype=np.float32)
    if csf_area.max() > 0:
        csf_area = csf_area / csf_area.max()

    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(slice_indices, area_fraction, label="area fraction", linewidth=2)
    axis.plot(slice_indices, central_dark_fraction, label="central dark fraction", linewidth=2)
    axis.plot(slice_indices, csf_area, label="CSF-like area norm", linewidth=2)

    for index in selection["expanded"]:
        axis.axvspan(index - 0.5, index + 0.5, color="cyan", alpha=0.05)
    for index in selection["retained"]:
        axis.axvspan(index - 0.5, index + 0.5, color="lime", alpha=0.08)

    axis.axvline(selection["ganglionic_anchor"], color="gold", linewidth=2.5, label="ganglionic anchor")
    axis.axvline(selection["supraganglionic_slice"], color="orange", linewidth=2.5, label="supraganglionic")
    axis.set_title(f"{scan_name}: slice-selection feature curves")
    axis.set_xlabel("slice index")
    axis.set_ylabel("normalised feature value")
    axis.set_ylim(-0.02, 1.05)
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_dir / f"{scan_name}_feature_plot.png", dpi=150)
    plt.close(figure)


def plot_brain_mask_qc(scan_name, scan_hu_volume, selection, output_dir, config):
    mask_features = selection["mask_features"]
    n_slices = len(scan_hu_volume)
    columns = 6
    rows = int(np.ceil(n_slices / columns))

    figure, axes = plt.subplots(rows, columns, figsize=(18, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for slice_index in range(n_slices):
        axis = axes[slice_index]
        brain_mask = mask_features[slice_index]["brain_mask"]
        bone_mask = mask_features[slice_index]["bone_mask"]

        axis.imshow(
            scan_hu_volume[slice_index],
            cmap="gray",
            vmin=config.brain_window_min,
            vmax=config.brain_window_max,
        )
        axis.imshow(np.ma.masked_where(~bone_mask, bone_mask), cmap="Reds", alpha=0.25)
        axis.imshow(np.ma.masked_where(~brain_mask, brain_mask), cmap="Greens", alpha=0.25)
        axis.set_title(
            f"{slice_index}\nbrain={mask_features[slice_index]['brain_mask_area']}",
            fontsize=8,
        )
        axis.axis("off")

    for axis in axes[n_slices:]:
        axis.axis("off")

    figure.suptitle(f"{scan_name}: brain mask QC (green=brain candidate, red=bone)")
    figure.tight_layout()
    figure.savefig(output_dir / f"{scan_name}_brain_mask_qc.png", dpi=150)
    plt.close(figure)


def plot_brain_only_qc(scan_name, scan_hu_volume, selection, output_dir, config):
    mask_features = selection["mask_features"]
    selected = set(selection["ganglionic_slices"] + selection["supraganglionic_slices"])
    anchor = selection["ganglionic_anchor"]
    n_slices = len(scan_hu_volume)
    columns = 6
    rows = int(np.ceil(n_slices / columns))

    figure, axes = plt.subplots(rows, columns, figsize=(18, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for slice_index in range(n_slices):
        axis = axes[slice_index]
        brain_mask = mask_features[slice_index]["brain_mask"]
        brain_only = np.where(brain_mask, scan_hu_volume[slice_index], config.brain_window_min)

        axis.imshow(
            brain_only,
            cmap="gray",
            vmin=config.brain_window_min,
            vmax=config.brain_window_max,
        )

        tags = [str(slice_index)]
        if slice_index == anchor:
            tags.append("G anchor")
        elif slice_index in selection["ganglionic_slices"]:
            tags.append("G")
        if slice_index in selection["supraganglionic_slices"]:
            tags.append("S")
        axis.set_title("\n".join(tags), fontsize=8)
        axis.axis("off")

        if slice_index == anchor:
            colour = "yellow"
            width = 3
        elif slice_index in selected:
            colour = "orange"
            width = 2.5
        else:
            colour = None
            width = 0

        if colour is not None:
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(colour)
                spine.set_linewidth(width)

    for axis in axes[n_slices:]:
        axis.axis("off")

    figure.suptitle(f"{scan_name}: brain-only QC view with skull/background hidden")
    figure.tight_layout()
    figure.savefig(output_dir / f"{scan_name}_brain_only_qc.png", dpi=150)
    plt.close(figure)
