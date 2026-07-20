#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate H&E-DAPI nuclear-pattern consistency.

The script compares spatial nuclear-density patterns rather than attempting
cell-by-cell nuclear matching across adjacent sections.

H&E processing
--------------
1. Extract the hematoxylin channel with HED colour deconvolution.
2. Robustly normalize the channel to [0, 1].
3. Optionally invert the intensity direction.
4. Apply Gaussian smoothing (default sigma = 2.0).
5. Summarize the map using a 9 x 9 grid of mean intensities.

DAPI processing
---------------
1. Read the DAPI patch as grayscale.
2. Robustly normalize to [0, 1].
3. Apply the same Gaussian smoothing.
4. Summarize with the same 9 x 9 grid.

Pearson and Spearman correlations are calculated for matched, shifted same-WSI
and random different-patient/different-WSI pairings.

Example
-------
python 05_calculate_nuclear_pattern_consistency.py \
    --he-dir /path/to/your_HE_patch_directory \
    --dapi-dir /path/to/your_DAPI_patch_directory \
    --metadata-table /path/to/your_patch_metadata.xlsx \
    --filename-column patch_filename \
    --wsi-column wsi_id \
    --patient-column patient_id \
    --output-dir /path/to/your_nuclear_pattern_results
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde, mannwhitneyu, pearsonr, spearmanr, wilcoxon
from skimage.color import rgb2hed

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
GROUP_ORDER = ["Matched", "Shifted control", "Random control"]
GROUP_COLORS = {
    "Matched": "#4C78A8",
    "Shifted control": "#2E8B57",
    "Random control": "#E68613",
}
LOGGER = logging.getLogger("nuclear_pattern_consistency")


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def normalize_stem(value: object) -> str:
    return re.sub(r"\s+", " ", Path(str(value)).stem.strip())


def build_index(directory: Path) -> Dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    index: Dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            stem = normalize_stem(path.name)
            if stem in index:
                raise RuntimeError(f"Duplicate filename stem '{stem}' in {directory}")
            index[stem] = path
    return index


def parse_wsi_and_coordinate(stem: str) -> tuple[str, Optional[tuple[int, int]]]:
    match = re.match(r"^(?P<wsi>.+)_(?P<x>-?\d+)_(?P<y>-?\d+)$", stem)
    if not match:
        return stem, None
    return match.group("wsi"), (int(match.group("x")), int(match.group("y")))


def load_metadata(path: Optional[str]) -> Optional[pd.DataFrame]:
    if not path:
        return None
    table_path = Path(path).expanduser().resolve()
    if not table_path.is_file():
        raise FileNotFoundError(f"Metadata table not found: {table_path}")
    if table_path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(table_path)
    if table_path.suffix.lower() == ".csv":
        return pd.read_csv(table_path)
    if table_path.suffix.lower() == ".tsv":
        return pd.read_csv(table_path, sep="\t")
    raise ValueError("Metadata table must be XLSX, XLS, CSV or TSV.")


def metadata_maps(
    table: Optional[pd.DataFrame],
    filename_column: str,
    wsi_column: str,
    patient_column: str,
) -> tuple[dict[str, str], dict[str, str]]:
    patch_to_patient: dict[str, str] = {}
    patch_to_wsi: dict[str, str] = {}
    if table is None:
        return patch_to_patient, patch_to_wsi

    table = table.copy()
    table.columns = [str(column).strip() for column in table.columns]
    if filename_column not in table.columns:
        raise ValueError(
            f"Column '{filename_column}' not found. Available: {list(table.columns)}"
        )
    for _, row in table.iterrows():
        stem = normalize_stem(row[filename_column])
        if not stem or stem.lower() == "nan":
            continue
        if patient_column in table.columns and pd.notna(row[patient_column]):
            patch_to_patient[stem] = str(row[patient_column]).strip()
        if wsi_column in table.columns and pd.notna(row[wsi_column]):
            patch_to_wsi[stem] = str(row[wsi_column]).strip()
    return patch_to_patient, patch_to_wsi


def robust_normalize(array: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros_like(array, dtype=np.float32)
    lower, upper = np.percentile(array[finite], [low, high])
    if upper <= lower:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)


def hematoxylin_map(path: Path, sigma: float, inverted: bool) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    hematoxylin = rgb2hed(rgb)[..., 0]
    hematoxylin = robust_normalize(hematoxylin)
    if inverted:
        hematoxylin = 1.0 - hematoxylin
    if sigma > 0:
        hematoxylin = gaussian_filter(hematoxylin, sigma=sigma)
        hematoxylin = robust_normalize(hematoxylin)
    return hematoxylin


def dapi_map(path: Path, target_shape: tuple[int, int], sigma: float) -> np.ndarray:
    image = Image.open(path).convert("L")
    if image.size != (target_shape[1], target_shape[0]):
        image = image.resize((target_shape[1], target_shape[0]), Image.Resampling.BILINEAR)
    dapi = robust_normalize(np.asarray(image, dtype=np.float32))
    if sigma > 0:
        dapi = gaussian_filter(dapi, sigma=sigma)
        dapi = robust_normalize(dapi)
    return dapi


def grid_vector(array: np.ndarray, grid_size: int) -> np.ndarray:
    height, width = array.shape
    y_edges = np.linspace(0, height, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_size + 1, dtype=int)
    values = []
    for row in range(grid_size):
        for column in range(grid_size):
            cell = array[y_edges[row]:y_edges[row + 1], x_edges[column]:x_edges[column + 1]]
            values.append(float(np.mean(cell)) if cell.size else np.nan)
    return np.asarray(values, dtype=np.float32)


def correlations(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(first) & np.isfinite(second)
    first = first[valid]
    second = second[valid]
    if len(first) < 3 or np.std(first) == 0 or np.std(second) == 0:
        return np.nan, np.nan
    return float(pearsonr(first, second).statistic), float(spearmanr(first, second).statistic)


def calibrate_orientation(
    stems: list[str],
    he_index: Dict[str, Path],
    dapi_index: Dict[str, Path],
    grid_size: int,
    sigma: float,
    maximum_samples: int,
    seed: int,
) -> tuple[bool, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    sample = stems
    if len(sample) > maximum_samples:
        sample = list(rng.choice(sample, maximum_samples, replace=False))

    rows = []
    for stem in sample:
        try:
            original = hematoxylin_map(he_index[stem], sigma=sigma, inverted=False)
            inverted = hematoxylin_map(he_index[stem], sigma=sigma, inverted=True)
            dapi = dapi_map(dapi_index[stem], original.shape, sigma=sigma)
            dapi_vector = grid_vector(dapi, grid_size)
            original_r, _ = correlations(grid_vector(original, grid_size), dapi_vector)
            inverted_r, _ = correlations(grid_vector(inverted, grid_size), dapi_vector)
            rows.append({
                "patch_id": stem,
                "pearson_original": original_r,
                "pearson_inverted": inverted_r,
            })
        except Exception as exc:
            LOGGER.warning("Orientation calibration failed for %s: %s", stem, exc)
    diagnostic = pd.DataFrame(rows)
    if diagnostic.empty:
        raise RuntimeError("Automatic hematoxylin-orientation calibration failed.")
    use_inverted = bool(
        np.nanmedian(diagnostic["pearson_inverted"])
        > np.nanmedian(diagnostic["pearson_original"])
    )
    return use_inverted, diagnostic


def choose_shifted(
    he_stem: str,
    candidates: list[str],
    mode: str,
    rng: np.random.Generator,
) -> Optional[str]:
    alternatives = [stem for stem in candidates if stem != he_stem]
    if not alternatives:
        return None
    if mode == "random":
        return str(rng.choice(alternatives))
    _, he_coordinate = parse_wsi_and_coordinate(he_stem)
    if he_coordinate is None:
        return str(rng.choice(alternatives))
    ranked = []
    for stem in alternatives:
        _, coordinate = parse_wsi_and_coordinate(stem)
        if coordinate is not None:
            distance = (coordinate[0] - he_coordinate[0]) ** 2 + (coordinate[1] - he_coordinate[1]) ** 2
            ranked.append((distance, stem))
    if not ranked:
        return str(rng.choice(alternatives))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return ranked[0][1]


def summarize(result: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["pearson_r", "spearman_r"]:
        for group in GROUP_ORDER:
            values = result.loc[result["group"] == group, metric].dropna().to_numpy(float)
            if values.size == 0:
                continue
            rows.append({
                "metric": metric,
                "group": group,
                "n": int(values.size),
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if values.size > 1 else np.nan,
                "median": float(np.median(values)),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            })
    return pd.DataFrame(rows)


def comparison_tests(result: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["pearson_r", "spearman_r"]:
        pivot = result.pivot_table(index="pair_id", columns="group", values=metric, aggfunc="first")
        matched_all = result.loc[result["group"] == "Matched", metric].dropna().to_numpy(float)
        for control in ["Shifted control", "Random control"]:
            if {"Matched", control}.issubset(pivot.columns):
                paired = pivot[["Matched", control]].dropna()
                if len(paired):
                    statistic, p_value = wilcoxon(
                        paired["Matched"], paired[control], alternative="greater", zero_method="wilcox"
                    )
                    rows.append({
                        "metric": metric,
                        "comparison": f"Matched vs {control}",
                        "test": "paired Wilcoxon signed-rank, one-sided",
                        "n": len(paired),
                        "statistic": statistic,
                        "p_value": p_value,
                        "median_difference": float(np.median(paired["Matched"] - paired[control])),
                    })
            control_all = result.loc[result["group"] == control, metric].dropna().to_numpy(float)
            if matched_all.size and control_all.size:
                statistic, p_value = mannwhitneyu(matched_all, control_all, alternative="greater")
                rows.append({
                    "metric": metric,
                    "comparison": f"Matched vs {control}",
                    "test": "Mann-Whitney U, one-sided",
                    "n": np.nan,
                    "statistic": statistic,
                    "p_value": p_value,
                    "median_difference": float(np.median(matched_all) - np.median(control_all)),
                })
    return pd.DataFrame(rows)


def plot_faceted_kde(result: pd.DataFrame, metric: str, output_dir: Path) -> None:
    values_all = result[metric].dropna().to_numpy(float)
    x_min = max(-1.0, float(np.quantile(values_all, 0.001) - 0.04))
    x_max = min(1.0, float(np.quantile(values_all, 0.999) + 0.03))
    x_grid = np.linspace(x_min, x_max, 500)

    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.2), sharex=True, dpi=300)
    for panel, (axis, group) in enumerate(zip(axes, GROUP_ORDER)):
        values = result.loc[result["group"] == group, metric].dropna().to_numpy(float)
        if values.size >= 5 and np.std(values) > 0:
            density = gaussian_kde(values)(x_grid)
            axis.plot(x_grid, density, color=GROUP_COLORS[group], linewidth=1.0)
            axis.fill_between(x_grid, density, color=GROUP_COLORS[group], alpha=0.15)
            axis.axvline(np.median(values), color=GROUP_COLORS[group], linestyle="--", linewidth=0.7)
        axis.text(0.02, 0.86, f"{group}\nmedian = {np.median(values):.3f}", transform=axis.transAxes, fontsize=6.5, va="top")
        axis.text(-0.14, 1.02, chr(ord("a") + panel), transform=axis.transAxes, fontsize=8.5, fontweight="bold", va="top")
        axis.set_ylabel("Density", fontsize=7)
        axis.tick_params(axis="both", labelsize=6.5, width=0.7)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[-1].set_xlabel("Nuclear-pattern correlation", fontsize=7)
    axes[-1].set_xlim(x_min, x_max)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(output_dir / f"nuclear_pattern_{metric}_faceted_kde.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"nuclear_pattern_{metric}_faceted_kde.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(args: argparse.Namespace) -> pd.DataFrame:
    he_dir = Path(args.he_dir).expanduser().resolve()
    dapi_dir = Path(args.dapi_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    he_index = build_index(he_dir)
    dapi_index = build_index(dapi_dir)
    common_stems = sorted(set(he_index) & set(dapi_index))
    if args.maximum_pairs is not None:
        common_stems = common_stems[: args.maximum_pairs]
    if not common_stems:
        raise RuntimeError("No same-name H&E-DAPI patch pairs were found.")

    table = load_metadata(args.metadata_table)
    patch_to_patient, patch_to_wsi = metadata_maps(
        table,
        args.filename_column,
        args.wsi_column,
        args.patient_column,
    )

    if args.he_orientation == "auto":
        use_inverted, diagnostic = calibrate_orientation(
            common_stems,
            he_index,
            dapi_index,
            args.grid_size,
            args.sigma,
            args.orientation_samples,
            args.seed,
        )
        diagnostic.to_csv(output_dir / "hematoxylin_orientation_diagnostic.csv", index=False, encoding="utf-8-sig")
    else:
        use_inverted = args.he_orientation == "inverted"

    dapi_wsi = {
        stem: patch_to_wsi.get(stem, parse_wsi_and_coordinate(stem)[0])
        for stem in dapi_index
    }
    wsi_groups: dict[str, list[str]] = {}
    for stem, wsi_id in dapi_wsi.items():
        wsi_groups.setdefault(wsi_id, []).append(stem)

    rng = np.random.default_rng(args.seed)
    dapi_stems = sorted(dapi_index)
    rows = []
    for index, he_stem in enumerate(common_stems, start=1):
        try:
            h_map = hematoxylin_map(he_index[he_stem], args.sigma, use_inverted)
            h_vector = grid_vector(h_map, args.grid_size)
        except Exception as exc:
            LOGGER.warning("Failed H&E map %s: %s", he_stem, exc)
            continue

        he_wsi = patch_to_wsi.get(he_stem, parse_wsi_and_coordinate(he_stem)[0])
        he_patient = patch_to_patient.get(he_stem)
        shifted = choose_shifted(he_stem, wsi_groups.get(he_wsi, []), args.shift_mode, rng)

        random_candidates = []
        if he_patient is not None:
            random_candidates = [
                stem for stem in dapi_stems
                if patch_to_patient.get(stem) not in {None, he_patient}
            ]
        if not random_candidates:
            random_candidates = [stem for stem in dapi_stems if dapi_wsi.get(stem) != he_wsi]
        random_stem = str(rng.choice(random_candidates)) if random_candidates else None

        for group, dapi_stem in [
            ("Matched", he_stem),
            ("Shifted control", shifted),
            ("Random control", random_stem),
        ]:
            if dapi_stem is None:
                continue
            try:
                d_map = dapi_map(dapi_index[dapi_stem], h_map.shape, args.sigma)
                pearson_r, spearman_r = correlations(h_vector, grid_vector(d_map, args.grid_size))
                rows.append({
                    "pair_id": he_stem,
                    "group": group,
                    "he_stem": he_stem,
                    "dapi_stem": dapi_stem,
                    "he_wsi_id": he_wsi,
                    "dapi_wsi_id": dapi_wsi.get(dapi_stem),
                    "he_patient_id": he_patient,
                    "dapi_patient_id": patch_to_patient.get(dapi_stem),
                    "grid_size": args.grid_size,
                    "gaussian_sigma": args.sigma,
                    "hematoxylin_orientation": "inverted" if use_inverted else "original",
                    "pearson_r": pearson_r,
                    "spearman_r": spearman_r,
                })
            except Exception as exc:
                LOGGER.warning("Failed pairing HE=%s, DAPI=%s: %s", he_stem, dapi_stem, exc)

        if index % 500 == 0 or index == len(common_stems):
            LOGGER.info("Processed %d/%d matched H&E patches", index, len(common_stems))

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("No nuclear-pattern correlations were calculated.")
    result.to_csv(output_dir / "nuclear_pattern_metrics_long_format.csv", index=False, encoding="utf-8-sig")
    summarize(result).to_csv(output_dir / "nuclear_pattern_summary_by_group.csv", index=False, encoding="utf-8-sig")
    comparison_tests(result).to_csv(output_dir / "nuclear_pattern_group_comparisons.csv", index=False, encoding="utf-8-sig")
    plot_faceted_kde(result, args.plot_metric, output_dir)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate grid-level H&E-DAPI nuclear-pattern consistency.")
    parser.add_argument("--he-dir", required=True, help="Path to your H&E patch directory.")
    parser.add_argument("--dapi-dir", required=True, help="Path to your DAPI patch directory.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metadata-table", default=None)
    parser.add_argument("--filename-column", default="patch_filename")
    parser.add_argument("--wsi-column", default="wsi_id")
    parser.add_argument("--patient-column", default="patient_id")
    parser.add_argument("--grid-size", type=int, default=9)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--he-orientation", choices=["auto", "original", "inverted"], default="auto")
    parser.add_argument("--orientation-samples", type=int, default=200)
    parser.add_argument("--shift-mode", choices=["nearest", "random"], default="random")
    parser.add_argument("--plot-metric", choices=["pearson_r", "spearman_r"], default="pearson_r")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maximum-pairs", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.grid_size < 2:
        parser.error("--grid-size must be at least 2.")
    if args.sigma < 0:
        parser.error("--sigma must be non-negative.")
    return args


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    result = run(args)
    LOGGER.info("Nuclear-pattern analysis completed with %d pair records", len(result))


if __name__ == "__main__":
    main()
