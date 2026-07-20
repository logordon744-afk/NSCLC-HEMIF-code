#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate normalized mutual information for paired H&E and mIF patches.

The analysis compares three pairing schemes:

- Matched: identical filename stems in the H&E and mIF folders.
- Shifted control: H&E paired with a different-coordinate mIF patch from the
  same WSI/chip.
- Random control: H&E paired with an mIF patch from a different patient; when
  patient metadata are unavailable, a different WSI/chip is used.

NMI is calculated with ``skimage.metrics.normalized_mutual_information`` using
Studholme's entropy normalization, for which values typically lie between 1 and
2. The script does not assume pixel-wise identity between modalities.

Example
-------
python 04_calculate_nmi.py \
    --he-dir /path/to/your_HE_patch_directory \
    --mif-dir /path/to/your_mIF_patch_directory \
    --metadata-table /path/to/your_patch_metadata.xlsx \
    --filename-column patch_filename \
    --wsi-column wsi_id \
    --patient-column patient_id \
    --output-dir /path/to/your_NMI_results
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
from scipy.stats import mannwhitneyu, wilcoxon
from skimage.metrics import normalized_mutual_information

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
GROUP_ORDER = ["Matched", "Shifted control", "Random control"]
GROUP_COLORS = {
    "Matched": "#4C78A8",
    "Shifted control": "#2E8B57",
    "Random control": "#E68613",
}
LOGGER = logging.getLogger("nmi_analysis")


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def normalize_stem(value: object) -> str:
    stem = Path(str(value)).stem.strip()
    return re.sub(r"\s+", " ", stem)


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
    """Parse ``<wsi_id>_<x>_<y>`` from a patch filename stem."""
    match = re.match(r"^(?P<wsi>.+)_(?P<x>-?\d+)_(?P<y>-?\d+)$", stem)
    if not match:
        return stem, None
    return match.group("wsi"), (int(match.group("x")), int(match.group("y")))


def load_table(path: Optional[str]) -> Optional[pd.DataFrame]:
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


def build_metadata_maps(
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
    required = {filename_column}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")

    for _, row in table.iterrows():
        stem = normalize_stem(row[filename_column])
        if not stem or stem.lower() == "nan":
            continue
        if patient_column in table.columns and pd.notna(row[patient_column]):
            patch_to_patient[stem] = str(row[patient_column]).strip()
        if wsi_column in table.columns and pd.notna(row[wsi_column]):
            patch_to_wsi[stem] = str(row[wsi_column]).strip()
    return patch_to_patient, patch_to_wsi


def read_grayscale(path: Path, target_shape: Optional[tuple[int, int]] = None) -> np.ndarray:
    image = Image.open(path).convert("L")
    if target_shape is not None and image.size != (target_shape[1], target_shape[0]):
        image = image.resize((target_shape[1], target_shape[0]), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def compute_nmi(he_path: Path, mif_path: Path, bins: int) -> float:
    he = read_grayscale(he_path)
    mif = read_grayscale(mif_path, target_shape=he.shape)
    return float(normalized_mutual_information(he, mif, bins=bins))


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

    _, he_coord = parse_wsi_and_coordinate(he_stem)
    if he_coord is None:
        return str(rng.choice(alternatives))
    coordinate_candidates = []
    for stem in alternatives:
        _, coordinate = parse_wsi_and_coordinate(stem)
        if coordinate is not None:
            distance = (coordinate[0] - he_coord[0]) ** 2 + (coordinate[1] - he_coord[1]) ** 2
            coordinate_candidates.append((distance, stem))
    if not coordinate_candidates:
        return str(rng.choice(alternatives))
    coordinate_candidates.sort(key=lambda item: (item[0], item[1]))
    return coordinate_candidates[0][1]


def summarize(result: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in GROUP_ORDER:
        values = result.loc[result["group"] == group, "nmi"].dropna().to_numpy(float)
        if values.size == 0:
            continue
        rows.append({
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
    pivot = result.pivot_table(index="pair_id", columns="group", values="nmi", aggfunc="first")
    matched_all = result.loc[result["group"] == "Matched", "nmi"].dropna().to_numpy(float)
    for control in ["Shifted control", "Random control"]:
        if {"Matched", control}.issubset(pivot.columns):
            paired = pivot[["Matched", control]].dropna()
            if len(paired):
                statistic, p_value = wilcoxon(
                    paired["Matched"],
                    paired[control],
                    alternative="greater",
                    zero_method="wilcox",
                )
                rows.append({
                    "comparison": f"Matched vs {control}",
                    "test": "paired Wilcoxon signed-rank, one-sided",
                    "n": len(paired),
                    "statistic": statistic,
                    "p_value": p_value,
                    "median_difference": float(np.median(paired["Matched"] - paired[control])),
                })
        control_all = result.loc[result["group"] == control, "nmi"].dropna().to_numpy(float)
        if matched_all.size and control_all.size:
            statistic, p_value = mannwhitneyu(matched_all, control_all, alternative="greater")
            rows.append({
                "comparison": f"Matched vs {control}",
                "test": "Mann-Whitney U, one-sided",
                "n": np.nan,
                "statistic": statistic,
                "p_value": p_value,
                "median_difference": float(np.median(matched_all) - np.median(control_all)),
            })
    return pd.DataFrame(rows)


def plot_distribution(result: pd.DataFrame, output_dir: Path) -> None:
    data = [result.loc[result["group"] == group, "nmi"].dropna().to_numpy(float) for group in GROUP_ORDER]
    fig, ax = plt.subplots(figsize=(3.45, 3.0), dpi=300)
    rng = np.random.default_rng(42)

    for position, (group, values) in enumerate(zip(GROUP_ORDER, data), start=1):
        displayed = values if len(values) <= 2000 else rng.choice(values, 2000, replace=False)
        jitter = rng.normal(0.0, 0.045, len(displayed))
        ax.scatter(
            np.full(len(displayed), position) + jitter,
            displayed,
            s=5,
            alpha=0.28,
            color=GROUP_COLORS[group],
            edgecolors="none",
            rasterized=True,
            zorder=2,
        )

    ax.boxplot(
        data,
        positions=np.arange(1, 4),
        widths=0.42,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor=(1, 1, 1, 0.82), edgecolor="black", linewidth=0.8, zorder=4),
        medianprops=dict(color="black", linewidth=1.0, zorder=6),
        whiskerprops=dict(color="black", linewidth=0.8, zorder=5),
        capprops=dict(color="black", linewidth=0.8, zorder=5),
    )
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Matched", "Shifted\ncontrol", "Random\ncontrol"], fontsize=7)
    ax.set_ylabel("Normalized mutual information (NMI)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5, width=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "nmi_distribution.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "nmi_distribution.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(args: argparse.Namespace) -> pd.DataFrame:
    he_dir = Path(args.he_dir).expanduser().resolve()
    mif_dir = Path(args.mif_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    he_index = build_index(he_dir)
    mif_index = build_index(mif_dir)
    matched_stems = sorted(set(he_index) & set(mif_index))
    if args.maximum_pairs is not None:
        matched_stems = matched_stems[: args.maximum_pairs]
    if not matched_stems:
        raise RuntimeError("No same-name H&E-mIF patch pairs were found.")

    table = load_table(args.metadata_table)
    patch_to_patient, patch_to_wsi = build_metadata_maps(
        table,
        args.filename_column,
        args.wsi_column,
        args.patient_column,
    )

    wsi_for_stem = {
        stem: patch_to_wsi.get(stem, parse_wsi_and_coordinate(stem)[0])
        for stem in mif_index
    }
    wsi_groups: dict[str, list[str]] = {}
    for stem, wsi_id in wsi_for_stem.items():
        wsi_groups.setdefault(wsi_id, []).append(stem)

    rng = np.random.default_rng(args.seed)
    mif_stems = sorted(mif_index)
    rows = []
    for index, he_stem in enumerate(matched_stems, start=1):
        he_wsi = patch_to_wsi.get(he_stem, parse_wsi_and_coordinate(he_stem)[0])
        he_patient = patch_to_patient.get(he_stem)

        pairings: list[tuple[str, Optional[str]]] = [("Matched", he_stem)]
        pairings.append((
            "Shifted control",
            choose_shifted(he_stem, wsi_groups.get(he_wsi, []), args.shift_mode, rng),
        ))

        random_candidates = []
        if he_patient is not None:
            random_candidates = [
                stem for stem in mif_stems
                if patch_to_patient.get(stem) not in {None, he_patient}
            ]
        if not random_candidates:
            random_candidates = [stem for stem in mif_stems if wsi_for_stem.get(stem) != he_wsi]
        random_stem = str(rng.choice(random_candidates)) if random_candidates else None
        pairings.append(("Random control", random_stem))

        for group, mif_stem in pairings:
            if mif_stem is None:
                continue
            try:
                value = compute_nmi(he_index[he_stem], mif_index[mif_stem], bins=args.bins)
                rows.append({
                    "pair_id": he_stem,
                    "group": group,
                    "he_stem": he_stem,
                    "mif_stem": mif_stem,
                    "he_wsi_id": he_wsi,
                    "mif_wsi_id": wsi_for_stem.get(mif_stem),
                    "he_patient_id": he_patient,
                    "mif_patient_id": patch_to_patient.get(mif_stem),
                    "nmi": value,
                    "bins": args.bins,
                })
            except Exception as exc:
                LOGGER.warning("Failed pair HE=%s, mIF=%s: %s", he_stem, mif_stem, exc)

        if index % 500 == 0 or index == len(matched_stems):
            LOGGER.info("Processed %d/%d matched H&E patches", index, len(matched_stems))

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("No NMI values were calculated.")
    result.to_csv(output_dir / "nmi_metrics_long_format.csv", index=False, encoding="utf-8-sig")
    summarize(result).to_csv(output_dir / "nmi_summary_by_group.csv", index=False, encoding="utf-8-sig")
    comparison_tests(result).to_csv(output_dir / "nmi_group_comparisons.csv", index=False, encoding="utf-8-sig")
    plot_distribution(result, output_dir)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate matched and negative-control H&E-mIF NMI distributions.")
    parser.add_argument("--he-dir", required=True, help="Path to your H&E patch directory.")
    parser.add_argument("--mif-dir", required=True, help="Path to your mIF composite patch directory.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metadata-table", default=None)
    parser.add_argument("--filename-column", default="patch_filename")
    parser.add_argument("--wsi-column", default="wsi_id")
    parser.add_argument("--patient-column", default="patient_id")
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--shift-mode", choices=["nearest", "random"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maximum-pairs", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.bins < 2:
        parser.error("--bins must be at least 2.")
    return args


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    result = run(args)
    LOGGER.info("NMI analysis completed with %d pair records", len(result))


if __name__ == "__main__":
    main()
