from __future__ import annotations

import argparse

from aspects_selector.config import DEFAULT_OUTPUT_DIR, DEFAULT_SCANS_DIR, SelectorConfig
from aspects_selector.runner import run_selector


def parse_args():
    parser = argparse.ArgumentParser(description="Select ASPECTS slices")
    parser.add_argument("--scan", action="append", default=[], help="scan name to process")
    parser.add_argument("--write-selected-slices", action="store_true", help="write selected slice PNGs")
    return parser.parse_args()


def build_config(args):
    return SelectorConfig(
        write_selected_slices_png=args.write_selected_slices,
    )


if __name__ == "__main__":
    parsed_args = parse_args()
    run_selector(DEFAULT_SCANS_DIR, DEFAULT_OUTPUT_DIR, build_config(parsed_args), scan_names=parsed_args.scan)
