#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Morphological denoising for single-channel fluorescence patch images.

The script implements the preprocessing described for the released dataset:

1. Convert each marker image to a scalar intensity image.
2. Determine a foreground threshold with Otsu's method.
3. Apply binary morphological opening with a 3 x 3 structuring element.
4. Preserve the original pixel intensities inside the cleaned foreground mask and
   set pixels outside the mask to zero.

The implementation is deterministic and does not contain hard-coded local paths.
Use command-line arguments to provide input and output directories.

Example
-------
python 01_morphological_denoising.py \
    --input-dir /path/to/your_marker_patch_directory \
    --output-dir /path/to/your_denoised_marker_patch_directory
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.morphology import binary_opening, remove_small_objects

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
LOGGER = logging.getLogger("morphological_denoising")


def configure_logging(verbose: bool = False) -> None:
    """Configure a compact, reproducible console logger."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def iter_images(root: Path, recursive: bool) -> Iterable[Path]:
    """Yield supported image files in a stable lexical order."""
    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def scalar_signal(image_array: np.ndarray) -> np.ndarray:
    """Convert a grayscale or RGB image to a scalar fluorescence signal image.

    For RGB pseudo-colour images, the maximum RGB channel is used so that a
    signal encoded predominantly in one colour channel is not attenuated by
    conventional luminance conversion.
    """
    array = np.asarray(image_array)
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[2] >= 3:
        return np.max(array[..., :3].astype(np.float32), axis=2)
    raise ValueError(f"Unsupported image shape: {array.shape}")


def build_clean_mask(
    signal: np.ndarray,
    kernel_size: int,
    minimum_object_size: int,
) -> tuple[np.ndarray, float]:
    """Generate an Otsu foreground mask followed by morphological opening."""
    finite = np.isfinite(signal)
    values = signal[finite]
    if values.size == 0 or np.max(values) <= np.min(values):
        return np.zeros(signal.shape, dtype=bool), float("nan")

    threshold = float(threshold_otsu(values))
    foreground = signal > threshold
    footprint = np.ones((kernel_size, kernel_size), dtype=bool)
    cleaned = binary_opening(foreground, footprint=footprint)

    if minimum_object_size > 1:
        cleaned = remove_small_objects(
            cleaned,
            min_size=minimum_object_size,
            connectivity=2,
        )

    return cleaned.astype(bool), threshold


def apply_mask(original: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep original intensities inside the mask and zero the background."""
    if original.ndim == 2:
        return np.where(mask, original, 0)
    if original.ndim == 3:
        return np.where(mask[..., None], original, 0)
    raise ValueError(f"Unsupported image shape: {original.shape}")


def save_image(array: np.ndarray, output_path: Path, jpeg_quality: int) -> None:
    """Save an array while preserving grayscale or RGB organization."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array)
    save_kwargs: dict[str, object] = {}
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        save_kwargs.update(
            quality=jpeg_quality,
            subsampling=0,
            optimize=True,
        )
    image.save(output_path, **save_kwargs)


def process_directory(args: argparse.Namespace) -> pd.DataFrame:
    """Process all images and return a per-file audit table."""
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = list(iter_images(input_dir, recursive=args.recursive))
    if not paths:
        raise RuntimeError(f"No supported image files found in: {input_dir}")

    rows: list[dict[str, object]] = []
    for index, input_path in enumerate(paths, start=1):
        relative = input_path.relative_to(input_dir)
        extension = args.output_extension or input_path.suffix.lower()
        if not extension.startswith("."):
            extension = f".{extension}"
        output_path = (output_dir / relative).with_suffix(extension)

        try:
            original = np.asarray(Image.open(input_path))
            signal = scalar_signal(original)
            mask, otsu_threshold = build_clean_mask(
                signal=signal,
                kernel_size=args.kernel_size,
                minimum_object_size=args.minimum_object_size,
            )
            denoised = apply_mask(original, mask)
            save_image(denoised, output_path, args.jpeg_quality)

            foreground_ratio = float(np.mean(mask)) if mask.size else float("nan")
            rows.append(
                {
                    "input_file": str(input_path),
                    "output_file": str(output_path),
                    "status": "processed",
                    "otsu_threshold": otsu_threshold,
                    "foreground_pixel_ratio": foreground_ratio,
                    "kernel_size": args.kernel_size,
                    "minimum_object_size": args.minimum_object_size,
                    "error": "",
                }
            )
        except Exception as exc:  # continue while preserving an audit trail
            LOGGER.exception("Failed to process %s", input_path)
            rows.append(
                {
                    "input_file": str(input_path),
                    "output_file": str(output_path),
                    "status": "failed",
                    "otsu_threshold": float("nan"),
                    "foreground_pixel_ratio": float("nan"),
                    "kernel_size": args.kernel_size,
                    "minimum_object_size": args.minimum_object_size,
                    "error": str(exc),
                }
            )

        if index % 500 == 0 or index == len(paths):
            LOGGER.info("Processed %d/%d images", index, len(paths))

    result = pd.DataFrame(rows)
    result.to_csv(
        output_dir / "morphological_denoising_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "input_directory": str(input_dir),
        "output_directory": str(output_dir),
        "images_discovered": int(len(paths)),
        "images_processed": int((result["status"] == "processed").sum()),
        "images_failed": int((result["status"] == "failed").sum()),
        "threshold_method": "Otsu global thresholding",
        "morphological_operation": "binary opening",
        "structuring_element": f"{args.kernel_size}x{args.kernel_size} square",
        "minimum_object_size": int(args.minimum_object_size),
    }
    with (output_dir / "morphological_denoising_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Denoise fluorescence images using Otsu thresholding and "
            "3x3 morphological opening."
        )
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Path to your marker image directory.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Path to your denoised marker image directory.",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=3,
        help="Odd square opening-kernel size. Default: 3.",
    )
    parser.add_argument(
        "--minimum-object-size",
        type=int,
        default=0,
        help="Optional minimum retained foreground area in pixels. Default: 0.",
    )
    parser.add_argument(
        "--output-extension",
        default=".jpg",
        help="Output extension, for example .jpg or .png. Default: .jpg.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality from 1 to 100. Default: 95.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Process nested subdirectories recursively.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.kernel_size < 1 or args.kernel_size % 2 == 0:
        parser.error("--kernel-size must be a positive odd integer.")
    if args.minimum_object_size < 0:
        parser.error("--minimum-object-size must be non-negative.")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100.")
    return args


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    result = process_directory(args)
    LOGGER.info(
        "Completed: %d processed, %d failed",
        int((result["status"] == "processed").sum()),
        int((result["status"] == "failed").sum()),
    )


if __name__ == "__main__":
    main()
