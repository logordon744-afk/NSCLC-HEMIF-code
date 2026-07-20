#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Filter paired patch sets using a 1.0% effective-signal criterion.

For each reference fluorescence channel, signal-positive pixels are identified by
Otsu thresholding followed by binary morphological opening with a 3 x 3 square
structuring element. A channel is considered to contain effective signal when at
least 1.0% of all patch pixels are positive. By default, a paired patch set is
retained when any specified marker channel satisfies this criterion.

All files belonging to a retained patch set are copied, hard-linked or symlinked
to a new dataset root while preserving the modality-folder organization.

Example
-------
python 03_filter_patches_by_effective_signal.py \
    --dataset-root /path/to/your_unfiltered_patch_dataset \
    --output-root /path/to/your_filtered_patch_dataset \
    --all-folders HEpatch mif DAPI CD4 CD20 CD38 CD66B FOXP3 \
    --reference-folders CD4 CD20 CD38 CD66B FOXP3 \
    --minimum-positive-ratio 0.01
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.morphology import binary_opening

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
LOGGER = logging.getLogger("effective_signal_filter")


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def build_index(directory: Path) -> Dict[str, Path]:
    """Index image files by case-sensitive filename stem."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Folder not found: {directory}")
    index: Dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        stem = path.stem.strip()
        if stem in index:
            raise RuntimeError(
                f"Duplicate filename stem '{stem}' in {directory}: "
                f"{index[stem]} and {path}"
            )
        index[stem] = path
    return index


def read_signal(path: Path) -> np.ndarray:
    """Read grayscale or RGB pseudo-colour fluorescence as a scalar signal."""
    array = np.asarray(Image.open(path))
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[2] >= 3:
        return np.max(array[..., :3].astype(np.float32), axis=2)
    raise ValueError(f"Unsupported image shape {array.shape}: {path}")


def positive_pixel_ratio(path: Path, kernel_size: int) -> tuple[float, float]:
    """Return cleaned positive-pixel ratio and Otsu threshold for one image."""
    signal = read_signal(path)
    finite = np.isfinite(signal)
    values = signal[finite]
    if values.size == 0 or np.max(values) <= np.min(values):
        return 0.0, float("nan")

    threshold = float(threshold_otsu(values))
    mask = signal > threshold
    footprint = np.ones((kernel_size, kernel_size), dtype=bool)
    mask = binary_opening(mask, footprint=footprint)
    return float(np.mean(mask)), threshold


def transfer_file(source: Path, destination: Path, mode: str) -> None:
    """Transfer a file using the requested reproducible strategy."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()

    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "hardlink":
        os.link(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source.resolve())
    else:
        raise ValueError(f"Unsupported transfer mode: {mode}")


def determine_keep(ratios: list[float], threshold: float, rule: str) -> bool:
    """Apply a documented patch-set inclusion rule."""
    if not ratios:
        return False
    positive_flags = [ratio >= threshold for ratio in ratios]
    if rule == "any":
        return any(positive_flags)
    if rule == "all":
        return all(positive_flags)
    if rule == "mean":
        return float(np.mean(ratios)) >= threshold
    raise ValueError(f"Unknown selection rule: {rule}")


def run_filter(args: argparse.Namespace) -> pd.DataFrame:
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    folder_indexes: dict[str, Dict[str, Path]] = {
        folder: build_index(dataset_root / folder)
        for folder in args.all_folders
    }
    reference_indexes = {
        folder: folder_indexes[folder]
        for folder in args.reference_folders
    }

    # Only complete patch sets are eligible for release.
    common_stems = sorted(set.intersection(*(set(index) for index in folder_indexes.values())))
    union_stems = set.union(*(set(index) for index in folder_indexes.values()))
    incomplete_count = len(union_stems) - len(common_stems)

    LOGGER.info("Complete paired patch sets: %d", len(common_stems))
    LOGGER.info("Incomplete stems excluded before signal filtering: %d", incomplete_count)
    if not common_stems:
        raise RuntimeError("No complete cross-folder patch sets were found.")

    rows: list[dict[str, object]] = []
    retained = 0
    for index, stem in enumerate(common_stems, start=1):
        row: dict[str, object] = {"patch_id": stem}
        ratios: list[float] = []

        try:
            for folder, image_index in reference_indexes.items():
                ratio, otsu_threshold = positive_pixel_ratio(
                    image_index[stem],
                    kernel_size=args.kernel_size,
                )
                ratios.append(ratio)
                row[f"{folder}_positive_pixel_ratio"] = ratio
                row[f"{folder}_otsu_threshold"] = otsu_threshold

            keep = determine_keep(
                ratios,
                threshold=args.minimum_positive_ratio,
                rule=args.selection_rule,
            )
            row["maximum_positive_pixel_ratio"] = float(np.max(ratios))
            row["mean_positive_pixel_ratio"] = float(np.mean(ratios))
            row["minimum_positive_ratio"] = args.minimum_positive_ratio
            row["selection_rule"] = args.selection_rule
            row["retained"] = keep
            row["status"] = "retained" if keep else "rejected_low_signal"
            row["error"] = ""

            if keep:
                for folder, image_index in folder_indexes.items():
                    source = image_index[stem]
                    destination = output_root / folder / source.name
                    transfer_file(source, destination, args.transfer_mode)
                retained += 1

        except Exception as exc:
            LOGGER.exception("Failed to evaluate patch set: %s", stem)
            row.update(retained=False, status="failed", error=str(exc))

        rows.append(row)
        if index % 500 == 0 or index == len(common_stems):
            LOGGER.info("Evaluated %d/%d patch sets", index, len(common_stems))

    result = pd.DataFrame(rows)
    result.to_csv(
        output_root / "effective_signal_filter_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "source_dataset_root": str(dataset_root),
        "filtered_dataset_root": str(output_root),
        "folders_required_for_complete_pair": args.all_folders,
        "reference_signal_folders": args.reference_folders,
        "complete_patch_sets_evaluated": len(common_stems),
        "incomplete_patch_stems_excluded": incomplete_count,
        "retained_patch_sets": int(retained),
        "rejected_or_failed_patch_sets": int(len(common_stems) - retained),
        "minimum_positive_ratio": args.minimum_positive_ratio,
        "minimum_positive_percentage": args.minimum_positive_ratio * 100.0,
        "positive_pixel_method": "Otsu thresholding followed by binary opening",
        "structuring_element": f"{args.kernel_size}x{args.kernel_size} square",
        "selection_rule": args.selection_rule,
        "transfer_mode": args.transfer_mode,
    }
    with (output_root / "effective_signal_filter_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter complete paired patch sets using a 1.0% effective-signal threshold."
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--all-folders",
        nargs="+",
        default=["HEpatch", "mif", "DAPI", "CD4", "CD20", "CD38", "CD66B", "FOXP3"],
        help="All folders required to form one complete paired patch set.",
    )
    parser.add_argument(
        "--reference-folders",
        nargs="+",
        default=["CD4", "CD20", "CD38", "CD66B", "FOXP3"],
        help="Fluorescence folders used to calculate effective signal.",
    )
    parser.add_argument(
        "--minimum-positive-ratio",
        type=float,
        default=0.01,
        help="Patch-level threshold as a fraction of all pixels. Default: 0.01.",
    )
    parser.add_argument(
        "--selection-rule",
        choices=["any", "all", "mean"],
        default="any",
        help="How reference-channel ratios determine patch-set retention.",
    )
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument(
        "--transfer-mode",
        choices=["copy", "hardlink", "symlink"],
        default="copy",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    missing_references = set(args.reference_folders) - set(args.all_folders)
    if missing_references:
        parser.error(
            "Every --reference-folders entry must also be listed in --all-folders: "
            + ", ".join(sorted(missing_references))
        )
    if not 0.0 <= args.minimum_positive_ratio <= 1.0:
        parser.error("--minimum-positive-ratio must be between 0 and 1.")
    if args.kernel_size < 1 or args.kernel_size % 2 == 0:
        parser.error("--kernel-size must be a positive odd integer.")
    return args


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    result = run_filter(args)
    LOGGER.info(
        "Filtering completed: %d retained from %d complete patch sets",
        int(result["retained"].fillna(False).sum()),
        len(result),
    )


if __name__ == "__main__":
    main()
