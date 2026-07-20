#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate marker-wise fluorescence signal quality for patch images.

For each marker patch, the script:

1. Converts grayscale or RGB pseudo-colour data to a scalar signal image.
2. Robustly normalizes intensities using the 0.5th and 99.5th percentiles.
3. Identifies signal-positive pixels using Otsu thresholding.
4. Applies binary morphological opening with a 3 x 3 square footprint.
5. Calculates the positive-pixel ratio.
6. Marks a patch as containing effective signal when the positive-pixel ratio is
   at least 1.0% by default.
7. For effective-signal patches, calculates:

   SNR = mean(signal pixels) / standard deviation(background pixels)
   SBR = mean(signal pixels) / mean(background pixels)
   CNR = [mean(signal pixels) - mean(background pixels)] /
         standard deviation(background pixels)

The reported SNR definition matches the marker-quality workflow used for the
accompanying dataset analysis.

Example
-------
python 06_calculate_marker_snr.py \
    --marker-dir CD4=/path/to/your_CD4_patch_directory \
    --marker-dir CD20=/path/to/your_CD20_patch_directory \
    --marker-dir CD38=/path/to/your_CD38_patch_directory \
    --marker-dir CD66B=/path/to/your_CD66B_patch_directory \
    --marker-dir FOXP3=/path/to/your_FOXP3_patch_directory \
    --output-dir /path/to/your_SNR_results
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
from skimage.morphology import binary_opening, remove_small_objects

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
DEFAULT_MARKER_ORDER = ["CD4", "CD20", "CD38", "CD66B", "FOXP3"]
LOGGER = logging.getLogger("marker_snr")


@dataclass(frozen=True)
class MarkerDirectory:
    marker: str
    path: Path


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_marker_directory(value: str) -> MarkerDirectory:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Marker directory must be MARKER=/path/to/folder")
    marker, raw_path = value.split("=", 1)
    marker = marker.strip()
    path = Path(raw_path).expanduser().resolve()
    if not marker:
        raise argparse.ArgumentTypeError("Marker name cannot be empty.")
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Marker directory not found: {path}")
    return MarkerDirectory(marker=marker, path=path)


def build_index(directory: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            stem = path.stem.strip()
            if stem in index:
                raise RuntimeError(f"Duplicate filename stem '{stem}' in {directory}")
            index[stem] = path
    return index


def load_expected_stems(
    metadata_table: Optional[str],
    filename_column: str,
    marker_indexes: dict[str, Dict[str, Path]],
) -> list[str]:
    if not metadata_table:
        return sorted(set.union(*(set(index) for index in marker_indexes.values())))

    path = Path(metadata_table).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Metadata table not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        table = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        table = pd.read_csv(path)
    elif path.suffix.lower() == ".tsv":
        table = pd.read_csv(path, sep="\t")
    else:
        raise ValueError("Metadata table must be XLSX, XLS, CSV or TSV.")

    table.columns = [str(column).strip() for column in table.columns]
    if filename_column not in table.columns:
        raise ValueError(
            f"Column '{filename_column}' not found. Available: {list(table.columns)}"
        )
    return sorted(
        table[filename_column]
        .dropna()
        .astype(str)
        .map(lambda value: Path(value).stem.strip())
        .drop_duplicates()
        .tolist()
    )


def read_scalar_signal(path: Path) -> np.ndarray:
    array = np.asarray(Image.open(path))
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[2] >= 3:
        return np.max(array[..., :3].astype(np.float32), axis=2)
    raise ValueError(f"Unsupported image shape {array.shape}: {path}")


def robust_normalize(
    array: np.ndarray,
    lower_percentile: float,
    upper_percentile: float,
) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros_like(array, dtype=np.float32)
    lower, upper = np.percentile(
        array[finite],
        [lower_percentile, upper_percentile],
    )
    if upper <= lower:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)


def build_positive_mask(
    normalized: np.ndarray,
    gaussian_sigma: float,
    kernel_size: int,
    minimum_object_size: int,
) -> tuple[np.ndarray, float]:
    work = normalized
    if gaussian_sigma > 0:
        work = gaussian_filter(work, sigma=gaussian_sigma)

    finite = np.isfinite(work)
    values = work[finite]
    if values.size == 0 or np.max(values) <= np.min(values):
        return np.zeros(work.shape, dtype=bool), float("nan")

    threshold = float(threshold_otsu(values))
    mask = work > threshold
    mask = binary_opening(
        mask,
        footprint=np.ones((kernel_size, kernel_size), dtype=bool),
    )
    if minimum_object_size > 1:
        mask = remove_small_objects(mask, min_size=minimum_object_size, connectivity=2)
    return mask.astype(bool), threshold


def calculate_metrics(
    marker: str,
    stem: str,
    path: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    raw = read_scalar_signal(path)
    normalized = robust_normalize(
        raw,
        args.lower_percentile,
        args.upper_percentile,
    )
    positive_mask, otsu_threshold = build_positive_mask(
        normalized,
        args.gaussian_sigma,
        args.kernel_size,
        args.minimum_object_size,
    )

    positive_pixels = int(np.count_nonzero(positive_mask))
    total_pixels = int(positive_mask.size)
    positive_ratio = positive_pixels / total_pixels if total_pixels else np.nan
    effective = bool(
        np.isfinite(positive_ratio)
        and positive_ratio >= args.minimum_positive_ratio
    )

    signal_values = normalized[positive_mask]
    background_values = normalized[~positive_mask]
    signal_mean = float(np.mean(signal_values)) if signal_values.size else np.nan
    background_mean = float(np.mean(background_values)) if background_values.size else np.nan
    background_std = (
        float(np.std(background_values, ddof=1))
        if background_values.size > 1
        else np.nan
    )

    epsilon = 1e-8
    if effective and np.isfinite(signal_mean) and np.isfinite(background_std) and background_std > epsilon:
        snr = signal_mean / background_std
        cnr = (signal_mean - background_mean) / background_std
    else:
        snr = np.nan
        cnr = np.nan

    if effective and np.isfinite(signal_mean) and np.isfinite(background_mean) and background_mean > epsilon:
        sbr = signal_mean / background_mean
    else:
        sbr = np.nan

    return {
        "patch_id": stem,
        "marker": marker,
        "file_path": str(path),
        "image_height": int(raw.shape[0]),
        "image_width": int(raw.shape[1]),
        "otsu_threshold_normalized": otsu_threshold,
        "positive_pixels": positive_pixels,
        "total_pixels": total_pixels,
        "positive_pixel_ratio": positive_ratio,
        "positive_pixel_percentage": positive_ratio * 100.0,
        "minimum_positive_ratio": args.minimum_positive_ratio,
        "is_effective_signal_positive": effective,
        "signal_mean_normalized": signal_mean,
        "background_mean_normalized": background_mean,
        "background_std_normalized": background_std,
        "snr_mean_signal_over_background_std": snr,
        "sbr_signal_over_background_mean": sbr,
        "cnr_signal_minus_background_over_background_std": cnr,
    }


def summarize(result: pd.DataFrame, expected_stems: list[str], indexes: dict[str, Dict[str, Path]]) -> pd.DataFrame:
    rows = []
    marker_order = [marker for marker in DEFAULT_MARKER_ORDER if marker in indexes]
    marker_order.extend(marker for marker in indexes if marker not in marker_order)

    for marker in marker_order:
        subset = result[result["marker"] == marker]
        ratios = subset["positive_pixel_ratio"].dropna().to_numpy(float)
        snr = subset["snr_mean_signal_over_background_std"].dropna().to_numpy(float)
        rows.append({
            "marker": marker,
            "expected_patch_count": len(expected_stems),
            "found_file_count": int(sum(stem in indexes[marker] for stem in expected_stems)),
            "analysed_patch_count": len(subset),
            "effective_signal_positive_patch_count": int(subset["is_effective_signal_positive"].fillna(False).sum()),
            "effective_signal_positive_patch_percentage": float(subset["is_effective_signal_positive"].fillna(False).mean() * 100.0) if len(subset) else np.nan,
            "positive_pixel_ratio_mean": float(np.mean(ratios)) if ratios.size else np.nan,
            "positive_pixel_ratio_sd": float(np.std(ratios, ddof=1)) if ratios.size > 1 else np.nan,
            "positive_pixel_ratio_median": float(np.median(ratios)) if ratios.size else np.nan,
            "positive_pixel_ratio_q1": float(np.quantile(ratios, 0.25)) if ratios.size else np.nan,
            "positive_pixel_ratio_q3": float(np.quantile(ratios, 0.75)) if ratios.size else np.nan,
            "snr_valid_patch_count": int(snr.size),
            "snr_mean": float(np.mean(snr)) if snr.size else np.nan,
            "snr_sd": float(np.std(snr, ddof=1)) if snr.size > 1 else np.nan,
            "snr_median": float(np.median(snr)) if snr.size else np.nan,
            "snr_q1": float(np.quantile(snr, 0.25)) if snr.size else np.nan,
            "snr_q3": float(np.quantile(snr, 0.75)) if snr.size else np.nan,
            "snr_min": float(np.min(snr)) if snr.size else np.nan,
            "snr_max": float(np.max(snr)) if snr.size else np.nan,
        })
    return pd.DataFrame(rows)


def plot_snr(result: pd.DataFrame, output_dir: Path, marker_order: list[str]) -> None:
    values = [
        result.loc[
            result["marker"] == marker,
            "snr_mean_signal_over_background_std",
        ].dropna().to_numpy(float)
        for marker in marker_order
    ]
    fig, axis = plt.subplots(figsize=(4.2, 2.8), dpi=300)
    axis.boxplot(
        values,
        vert=False,
        labels=marker_order,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor="white", edgecolor="black", linewidth=0.8),
        medianprops=dict(color="black", linewidth=1.0),
        whiskerprops=dict(color="black", linewidth=0.8),
        capprops=dict(color="black", linewidth=0.8),
    )
    axis.set_xlabel("Signal-to-noise ratio", fontsize=7)
    axis.tick_params(axis="both", labelsize=6.5, width=0.7)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "marker_snr_horizontal_boxplots.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "marker_snr_horizontal_boxplots.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(args: argparse.Namespace) -> pd.DataFrame:
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    marker_specs: list[MarkerDirectory] = args.marker_dir
    indexes = {spec.marker: build_index(spec.path) for spec in marker_specs}
    expected_stems = load_expected_stems(
        args.metadata_table,
        args.filename_column,
        indexes,
    )
    if not expected_stems:
        raise RuntimeError("No patch stems were found for analysis.")

    rows = []
    for marker_index, spec in enumerate(marker_specs, start=1):
        image_index = indexes[spec.marker]
        missing = 0
        for patch_index, stem in enumerate(expected_stems, start=1):
            path = image_index.get(stem)
            if path is None:
                missing += 1
                continue
            try:
                rows.append(calculate_metrics(spec.marker, stem, path, args))
            except Exception as exc:
                LOGGER.warning("Failed %s/%s: %s", spec.marker, stem, exc)
            if patch_index % 1000 == 0:
                LOGGER.info(
                    "%s: processed %d/%d expected patch names",
                    spec.marker,
                    patch_index,
                    len(expected_stems),
                )
        LOGGER.info(
            "Marker %s completed (%d files analysed, %d expected files missing)",
            spec.marker,
            sum(row["marker"] == spec.marker for row in rows),
            missing,
        )

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("No marker images were analysed.")

    summary = summarize(result, expected_stems, indexes)
    result.to_csv(output_dir / "marker_signal_quality_long_format.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "marker_signal_quality_summary.csv", index=False, encoding="utf-8-sig")
    try:
        summary.to_excel(output_dir / "marker_signal_quality_summary.xlsx", index=False)
    except Exception as exc:
        LOGGER.warning("Could not write XLSX summary: %s", exc)

    marker_order = [marker for marker in DEFAULT_MARKER_ORDER if marker in indexes]
    marker_order.extend(marker for marker in indexes if marker not in marker_order)
    plot_snr(result, output_dir, marker_order)

    with (output_dir / "marker_signal_quality_report.txt").open("w", encoding="utf-8") as handle:
        handle.write("Marker-wise fluorescence signal quality\n")
        handle.write("=" * 60 + "\n")
        handle.write("Positive pixels: Otsu thresholding after robust normalization, followed by morphological opening.\n")
        handle.write(f"Opening footprint: {args.kernel_size}x{args.kernel_size} square.\n")
        handle.write(f"Effective-signal threshold: {args.minimum_positive_ratio * 100.0:.1f}% of all patch pixels.\n")
        handle.write("SNR = mean signal intensity / standard deviation of background intensity.\n")
        handle.write("SNR is reported only for patches meeting the effective-signal criterion.\n\n")
        handle.write(summary.to_string(index=False))
        handle.write("\n")

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate marker-wise positive-pixel ratios and fluorescence SNR.")
    parser.add_argument(
        "--marker-dir",
        action="append",
        required=True,
        type=parse_marker_directory,
        metavar="MARKER=PATH",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metadata-table", default=None)
    parser.add_argument("--filename-column", default="patch_filename")
    parser.add_argument("--minimum-positive-ratio", type=float, default=0.01)
    parser.add_argument("--lower-percentile", type=float, default=0.5)
    parser.add_argument("--upper-percentile", type=float, default=99.5)
    parser.add_argument("--gaussian-sigma", type=float, default=0.0)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--minimum-object-size", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    markers = [spec.marker for spec in args.marker_dir]
    if len(markers) != len(set(markers)):
        parser.error("Each marker name supplied with --marker-dir must be unique.")
    if not 0.0 <= args.minimum_positive_ratio <= 1.0:
        parser.error("--minimum-positive-ratio must be between 0 and 1.")
    if not 0 <= args.lower_percentile < args.upper_percentile <= 100:
        parser.error("Normalization percentiles must satisfy 0 <= lower < upper <= 100.")
    if args.kernel_size < 1 or args.kernel_size % 2 == 0:
        parser.error("--kernel-size must be a positive odd integer.")
    if args.minimum_object_size < 0:
        parser.error("--minimum-object-size must be non-negative.")
    if args.gaussian_sigma < 0:
        parser.error("--gaussian-sigma must be non-negative.")
    return args


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    result = run(args)
    LOGGER.info("Marker signal-quality analysis completed with %d records", len(result))


if __name__ == "__main__":
    main()
