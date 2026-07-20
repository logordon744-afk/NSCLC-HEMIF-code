#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract coordinate-matched patches from registered whole-slide images.

All modalities are cropped using the same top-left pixel coordinate in a shared,
registered coordinate system. Output files are organized by modality and use the
filename convention:

    <chip_id>_<x>_<y>.jpg

where ``chip_id`` identifies one WSI/tissue core and ``x, y`` are level-0 pixel
coordinates in the registered WSI.

Two coordinate sources are supported:

1. A CSV table containing columns ``x`` and ``y`` (recommended when coordinates
   have already been selected).
2. A deterministic sliding-window grid over the common image extent.

Example
-------
python 02_extract_coordinate_matched_patches.py \
    --image HEpatch=/path/to/your_registered_HE_WSI.tif \
    --image mif=/path/to/your_registered_mIF_WSI.tif \
    --image DAPI=/path/to/your_registered_DAPI_WSI.tif \
    --chip-id YOUR_CHIP_IDENTIFIER \
    --output-root /path/to/your_output_dataset \
    --patch-size 270 \
    --stride 270
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    import pyvips
except Exception as exc:  # pragma: no cover - dependency error is user-facing
    raise ImportError(
        "pyvips is required for WSI patch extraction. Install Python bindings "
        "with 'pip install pyvips' and install the libvips system library."
    ) from exc

LOGGER = logging.getLogger("coordinate_matched_patch_extraction")


@dataclass(frozen=True)
class ImageSpec:
    """One registered image and its output modality folder."""

    modality: str
    path: Path


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_image_spec(value: str) -> ImageSpec:
    """Parse ``MODALITY=/path/to/image`` command-line syntax."""
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "Image specification must be MODALITY=/path/to/image"
        )
    modality, raw_path = value.split("=", 1)
    modality = modality.strip()
    path = Path(raw_path).expanduser().resolve()
    if not modality:
        raise argparse.ArgumentTypeError("Modality name cannot be empty.")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Image file not found: {path}")
    return ImageSpec(modality=modality, path=path)


def safe_chip_id(value: str) -> str:
    """Remove path separators while preserving informative punctuation."""
    cleaned = value.strip()
    cleaned = re.sub(r"[\\/]", "_", cleaned)
    if not cleaned:
        raise ValueError("chip_id cannot be empty")
    return cleaned


def open_registered_image(path: Path) -> pyvips.Image:
    """Open an image lazily and sequentially for memory-efficient cropping."""
    return pyvips.Image.new_from_file(str(path), access="random")


def read_coordinates_csv(path: Path, x_col: str, y_col: str) -> list[tuple[int, int]]:
    """Read and deduplicate top-left pixel coordinates from a CSV table."""
    table = pd.read_csv(path)
    missing = {x_col, y_col} - set(table.columns)
    if missing:
        raise ValueError(
            f"Coordinate table is missing columns {sorted(missing)}. "
            f"Available columns: {list(table.columns)}"
        )

    coordinates: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for _, row in table.iterrows():
        x = int(row[x_col])
        y = int(row[y_col])
        coordinate = (x, y)
        if coordinate not in seen:
            coordinates.append(coordinate)
            seen.add(coordinate)
    return coordinates


def sliding_window_coordinates(
    width: int,
    height: int,
    patch_size: int,
    stride: int,
) -> Iterable[tuple[int, int]]:
    """Yield complete sliding-window coordinates inside the common image extent."""
    if width < patch_size or height < patch_size:
        return []
    return (
        (x, y)
        for y in range(0, height - patch_size + 1, stride)
        for x in range(0, width - patch_size + 1, stride)
    )


def prepare_for_jpeg(image: pyvips.Image) -> pyvips.Image:
    """Convert arbitrary numeric image values to an 8-bit JPEG-compatible image."""
    if image.format == "uchar":
        output = image
    else:
        minimum = float(image.min())
        maximum = float(image.max())
        if maximum <= minimum:
            output = image.new_from_image(0).cast("uchar")
        else:
            output = ((image - minimum) * (255.0 / (maximum - minimum))).cast("uchar")

    if output.bands == 2:  # grayscale plus alpha
        output = output[0]
    elif output.bands >= 4:  # use first three display channels
        output = output.extract_band(0, n=3)
    return output


def write_patch(
    patch: pyvips.Image,
    output_path: Path,
    jpeg_quality: int,
) -> None:
    """Write a patch using a filename-controlled output encoder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        prepare_for_jpeg(patch).jpegsave(
            str(output_path),
            Q=jpeg_quality,
            subsample_mode="off",
            optimize_coding=True,
            strip=True,
        )
    elif suffix == ".png":
        patch.pngsave(str(output_path), compression=6, strip=True)
    elif suffix in {".tif", ".tiff"}:
        patch.tiffsave(str(output_path), compression="lzw", strip=True)
    else:
        raise ValueError(f"Unsupported output extension: {suffix}")


def extract(args: argparse.Namespace) -> pd.DataFrame:
    """Extract all coordinate-matched patches and return an audit manifest."""
    image_specs: list[ImageSpec] = args.image
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    chip_id = safe_chip_id(args.chip_id)

    opened = {
        spec.modality: open_registered_image(spec.path)
        for spec in image_specs
    }
    common_width = min(image.width for image in opened.values())
    common_height = min(image.height for image in opened.values())

    LOGGER.info("Common registered extent: %d x %d pixels", common_width, common_height)
    for spec in image_specs:
        image = opened[spec.modality]
        LOGGER.info(
            "%s: %s (%d x %d, %d bands, %s)",
            spec.modality,
            spec.path,
            image.width,
            image.height,
            image.bands,
            image.format,
        )

    if args.coordinates_csv:
        coordinates = read_coordinates_csv(
            Path(args.coordinates_csv).expanduser().resolve(),
            args.x_column,
            args.y_column,
        )
    else:
        coordinates = list(
            sliding_window_coordinates(
                common_width,
                common_height,
                args.patch_size,
                args.stride,
            )
        )

    if args.maximum_patches is not None:
        coordinates = coordinates[: args.maximum_patches]
    if not coordinates:
        raise RuntimeError("No valid extraction coordinates were generated.")

    extension = args.output_extension
    if not extension.startswith("."):
        extension = f".{extension}"

    manifest_rows: list[dict[str, object]] = []
    for index, (x, y) in enumerate(coordinates, start=1):
        patch_id = f"{chip_id}_{x}_{y}"
        within_bounds = (
            x >= 0
            and y >= 0
            and x + args.patch_size <= common_width
            and y + args.patch_size <= common_height
        )

        row: dict[str, object] = {
            "patch_id": patch_id,
            "chip_id": chip_id,
            "x": x,
            "y": y,
            "patch_size": args.patch_size,
            "status": "extracted" if within_bounds else "skipped_out_of_bounds",
            "error": "",
        }

        if not within_bounds:
            manifest_rows.append(row)
            continue

        try:
            for spec in image_specs:
                patch = opened[spec.modality].crop(
                    x,
                    y,
                    args.patch_size,
                    args.patch_size,
                )
                output_path = output_root / spec.modality / f"{patch_id}{extension}"
                write_patch(patch, output_path, args.jpeg_quality)
                row[f"{spec.modality}_file"] = str(output_path)
        except Exception as exc:
            LOGGER.exception("Failed at coordinate (%d, %d)", x, y)
            row["status"] = "failed"
            row["error"] = str(exc)

        manifest_rows.append(row)
        if index % 500 == 0 or index == len(coordinates):
            LOGGER.info("Processed %d/%d coordinates", index, len(coordinates))

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(
        output_root / f"{chip_id}_patch_extraction_manifest.csv",
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract identical coordinates from registered multimodal WSIs."
    )
    parser.add_argument(
        "--image",
        action="append",
        required=True,
        type=parse_image_spec,
        metavar="MODALITY=PATH",
        help=(
            "Registered input image and output folder name. Repeat this option "
            "for HEpatch, mif, DAPI and marker channels."
        ),
    )
    parser.add_argument(
        "--chip-id",
        required=True,
        help="WSI/tissue-core identifier used in every patch filename.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Root directory for modality-specific output folders.",
    )
    parser.add_argument("--patch-size", type=int, default=270)
    parser.add_argument(
        "--stride",
        type=int,
        default=270,
        help="Sliding-window stride when no coordinate CSV is supplied.",
    )
    parser.add_argument(
        "--coordinates-csv",
        default=None,
        help="Optional CSV containing exact top-left patch coordinates.",
    )
    parser.add_argument("--x-column", default="x")
    parser.add_argument("--y-column", default="y")
    parser.add_argument(
        "--maximum-patches",
        type=int,
        default=None,
        help="Optional limit for a test run.",
    )
    parser.add_argument("--output-extension", default=".jpg")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    modalities = [spec.modality for spec in args.image]
    if len(modalities) != len(set(modalities)):
        parser.error("Each modality name supplied with --image must be unique.")
    if args.patch_size <= 0 or args.stride <= 0:
        parser.error("--patch-size and --stride must be positive integers.")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100.")
    return args


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    manifest = extract(args)
    LOGGER.info(
        "Extraction completed: %d extracted, %d skipped/failed",
        int((manifest["status"] == "extracted").sum()),
        int((manifest["status"] != "extracted").sum()),
    )


if __name__ == "__main__":
    main()
