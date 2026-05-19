from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCANS_DIR = PROJECT_ROOT / "scans"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "slice_selection"


@dataclass(frozen=True)
class SelectorConfig:
    area_threshold: float = 0.85
    retained_margin_slices: int = 2
    brain_window_min: int = 0
    brain_window_max: int = 80
    head_min_hu: int = -300
    bone_min_hu: int = 150
    brain_soft_tissue_min_hu: int = -20
    brain_soft_tissue_max_hu: int = 100
    region_valid_min_hu: int = 15
    region_valid_max_hu: int = 80
    roi_rounding_radius: int = 2
    roi_bounds_erode_radius: int = 8
    roi_bone_clearance_radius: int = 3
    cortical_roi_depth_fraction: float = 0.12
    cortical_lateral_min_fraction: float = 0.52
    min_region_valid_fraction: float = 0.35
    csf_min_hu: int = -5
    csf_max_hu: int = 18
    supraganglionic_offset_mm: float = 10.0
    diffuse_dark_fraction_threshold: float = 0.08
    high_dark_fraction_threshold: float = 0.18
    min_anchor_slice_fraction: float = 0.20
    max_anchor_slice_fraction: float = 0.85
    min_retained_slice_count: int = 6
    fallback_min_area_fraction: float = 0.50
    min_selection_score: float = 0.45
    write_selected_slices_png: bool = False
    write_feature_plot_png: bool = False
    write_brain_mask_qc_png: bool = False
    write_brain_only_qc_png: bool = False
