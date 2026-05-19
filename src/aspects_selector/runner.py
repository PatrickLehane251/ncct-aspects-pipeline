from __future__ import annotations

import json
from dataclasses import asdict

from .config import SelectorConfig
from .dicom_io import load_scan
from .plotting import plot_brain_mask_qc, plot_brain_only_qc, plot_feature_curves, plot_selection
from .selector import select_aspects_slices
from .utils import write_csv


def iter_scan_dirs(scans_dir):
    if not scans_dir.exists():
        raise FileNotFoundError(f"Scans directory not found: {scans_dir}")

    return sorted(path for path in scans_dir.iterdir() if path.is_dir())


def run_selector(scans_dir, output_dir, config: SelectorConfig | None = None, scan_names=None):
    config = config or SelectorConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    wanted_scans = set(scan_names or [])
    summary_rows = []
    feature_rows = []
    metadata_rows = []

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(asdict(config), config_file, indent=2)

    for scan_dir in iter_scan_dirs(scans_dir):
        if wanted_scans and scan_dir.name not in wanted_scans:
            continue
        print(f"\n=== {scan_dir.name} ===")
        scan_hu_volume, z_positions, metadata = load_scan(scan_dir)
        selection = select_aspects_slices(scan_hu_volume, z_positions, config)
        if config.write_selected_slices_png:
            plot_selection(scan_dir.name, scan_hu_volume, selection, output_dir, config)
        if config.write_feature_plot_png:
            plot_feature_curves(scan_dir.name, selection, output_dir)
        if config.write_brain_mask_qc_png:
            plot_brain_mask_qc(scan_dir.name, scan_hu_volume, selection, output_dir, config)
        if config.write_brain_only_qc_png:
            plot_brain_only_qc(scan_dir.name, scan_hu_volume, selection, output_dir, config)
        metadata_rows.append(metadata)

        summary_row = {
            "scan": scan_dir.name,
            "ganglionic_anchor": selection["ganglionic_anchor"],
            "ganglionic_slices": ";".join(str(index) for index in selection["ganglionic_slices"]),
            "supraganglionic_slice": selection["supraganglionic_slice"],
            "supraganglionic_slices": ";".join(str(index) for index in selection["supraganglionic_slices"]),
            "retained_slices": ";".join(str(int(index)) for index in selection["retained"]),
            "expanded_search_slices": ";".join(str(int(index)) for index in selection["expanded"]),
            "actual_search_slices": ";".join(str(int(index)) for index in selection["search_indices"]),
            "selection_score": round(selection["score"], 4),
            "score_margin": round(selection["score_margin"], 4),
            "selection_method": selection["selection_method"],
        }
        summary_rows.append(summary_row)

        for row in selection["features"]:
            feature_row = {"scan": scan_dir.name}
            feature_row.update(row)
            feature_rows.append(feature_row)

        print("Ganglionic anchor:", selection["ganglionic_anchor"])
        print("Ganglionic slices:", selection["ganglionic_slices"])
        print("Supraganglionic slices:", selection["supraganglionic_slices"])

    write_csv(output_dir / "selected_aspects_slices.csv", summary_rows)
    write_csv(output_dir / "slice_selection_features.csv", feature_rows)
    write_csv(output_dir / "scan_metadata.csv", metadata_rows)
    print(f"\nWrote {output_dir / 'selected_aspects_slices.csv'}")
    print(f"Wrote {output_dir / 'slice_selection_features.csv'}")
    print(f"Wrote {output_dir / 'scan_metadata.csv'}")
    print(f"Wrote {output_dir / 'run_config.json'}")
