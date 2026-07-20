# Reproducible preprocessing and technical-validation scripts for paired H&E–mIF patches

This repository contains standalone Python scripts used to document a paired H&E–multiplex immunofluorescence (mIF) image-dataset workflow. The code is organized so that each processing or validation step can be run independently from the command line. No institution-specific storage paths are embedded in the source code.

## Released scripts

| Script | Purpose |
|---|---|
| `01_morphological_denoising.py` | Otsu thresholding followed by 3 × 3 morphological opening for marker-channel denoising. |
| `02_extract_coordinate_matched_patches.py` | Extracts identical 270 × 270 pixel coordinates from registered H&E, mIF, DAPI and marker WSIs. |
| `03_filter_patches_by_effective_signal.py` | Retains complete paired patch sets meeting a 1.0% effective-signal criterion. |
| `04_calculate_nmi.py` | Calculates matched, shifted same-WSI and random-control H&E–mIF normalized mutual information. |
| `05_calculate_nuclear_pattern_consistency.py` | Calculates grid-level hematoxylin–DAPI Pearson and Spearman correlations. |
| `06_calculate_marker_snr.py` | Calculates marker-wise positive-pixel ratios, SNR, SBR and CNR. |

## Expected released patch structure

```text
YOUR_DATASET_ROOT/
├── HEpatch/
├── mif/
├── DAPI/
├── CD4/
├── CD20/
├── CD38/
├── CD66B/
└── FOXP3/
```

The same filename stem across the eight folders identifies one coordinate-matched patch set. The recommended filename convention is:

```text
<WSI_OR_CHIP_IDENTIFIER>_<X_COORDINATE>_<Y_COORDINATE>.jpg
```

The WSI/chip identifier refers to one whole-slide or tissue-core image record. The final two integer fields are the top-left level-0 pixel coordinates of the patch in the registered WSI coordinate system.

## Installation

A clean virtual environment is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`02_extract_coordinate_matched_patches.py` uses `pyvips`. In addition to the Python package, the operating system must provide the `libvips` library.

Ubuntu/Debian example:

```bash
sudo apt-get install libvips libvips-tools
```

## 1. Morphological denoising

```bash
python 01_morphological_denoising.py \
  --input-dir /path/to/your_marker_patch_directory \
  --output-dir /path/to/your_denoised_marker_patch_directory \
  --kernel-size 3 \
  --output-extension .jpg \
  --jpeg-quality 95
```

Method: grayscale/scalar fluorescence signal → Otsu global threshold → binary opening with a 3 × 3 square footprint → original intensities retained inside the cleaned mask.

Run the script separately for each marker directory when channel-specific denoised images are required.

## 2. Coordinate-matched patch extraction

The script accepts repeated `--image MODALITY=PATH` arguments. Every input image must already be mapped to the same registered pixel coordinate system.

```bash
python 02_extract_coordinate_matched_patches.py \
  --image HEpatch=/path/to/your_registered_HE_WSI.tif \
  --image mif=/path/to/your_registered_mIF_composite_WSI.tif \
  --image DAPI=/path/to/your_registered_DAPI_WSI.tif \
  --image CD4=/path/to/your_registered_CD4_WSI.tif \
  --image CD20=/path/to/your_registered_CD20_WSI.tif \
  --image CD38=/path/to/your_registered_CD38_WSI.tif \
  --image CD66B=/path/to/your_registered_CD66B_WSI.tif \
  --image FOXP3=/path/to/your_registered_FOXP3_WSI.tif \
  --chip-id YOUR_WSI_OR_CHIP_IDENTIFIER \
  --output-root /path/to/your_unfiltered_patch_dataset \
  --patch-size 270 \
  --stride 270 \
  --output-extension .jpg \
  --jpeg-quality 95
```

To use a predefined coordinate list instead of a sliding window, supply a CSV containing `x` and `y` columns:

```bash
python 02_extract_coordinate_matched_patches.py \
  --image HEpatch=/path/to/your_registered_HE_WSI.tif \
  --image mif=/path/to/your_registered_mIF_composite_WSI.tif \
  --chip-id YOUR_WSI_OR_CHIP_IDENTIFIER \
  --output-root /path/to/your_unfiltered_patch_dataset \
  --coordinates-csv /path/to/your_coordinate_table.csv \
  --x-column x \
  --y-column y \
  --patch-size 270
```

## 3. 1.0% effective-signal filtering

By default, the script requires all eight files to exist and retains a patch set when at least one of the five marker channels contains signal-positive pixels covering at least 1.0% of the patch area.

```bash
python 03_filter_patches_by_effective_signal.py \
  --dataset-root /path/to/your_unfiltered_patch_dataset \
  --output-root /path/to/your_filtered_patch_dataset \
  --all-folders HEpatch mif DAPI CD4 CD20 CD38 CD66B FOXP3 \
  --reference-folders CD4 CD20 CD38 CD66B FOXP3 \
  --minimum-positive-ratio 0.01 \
  --selection-rule any \
  --kernel-size 3 \
  --transfer-mode copy
```

The positive-pixel threshold is determined separately for every reference patch by Otsu thresholding. The value `0.01` is a patch-level area criterion, not a pixel-intensity threshold.

## 4. NMI analysis

```bash
python 04_calculate_nmi.py \
  --he-dir /path/to/your_filtered_patch_dataset/HEpatch \
  --mif-dir /path/to/your_filtered_patch_dataset/mif \
  --metadata-table /path/to/your_patch_metadata.xlsx \
  --filename-column patch_filename \
  --wsi-column wsi_id \
  --patient-column patient_id \
  --output-dir /path/to/your_NMI_results \
  --bins 64 \
  --shift-mode random \
  --seed 42
```

The script uses `skimage.metrics.normalized_mutual_information`, which implements the entropy-normalized definition:

```text
NMI = [H(A) + H(B)] / H(A,B)
```

This form typically ranges from 1 to 2. It is therefore expected that reported values can be greater than 1.

## 5. Nuclear-pattern consistency

```bash
python 05_calculate_nuclear_pattern_consistency.py \
  --he-dir /path/to/your_filtered_patch_dataset/HEpatch \
  --dapi-dir /path/to/your_filtered_patch_dataset/DAPI \
  --metadata-table /path/to/your_patch_metadata.xlsx \
  --filename-column patch_filename \
  --wsi-column wsi_id \
  --patient-column patient_id \
  --output-dir /path/to/your_nuclear_pattern_results \
  --grid-size 9 \
  --sigma 2.0 \
  --he-orientation auto \
  --shift-mode random \
  --seed 42
```

This analysis does not segment individual nuclei. It compares 81-dimensional grid summaries of a hematoxylin-derived nuclear-density map and a DAPI-derived nuclear-density map.

For a final frozen analysis, the orientation selected during an initial calibration can be fixed with either `--he-orientation original` or `--he-orientation inverted`.

## 6. Marker-wise SNR

```bash
python 06_calculate_marker_snr.py \
  --marker-dir CD4=/path/to/your_filtered_patch_dataset/CD4 \
  --marker-dir CD20=/path/to/your_filtered_patch_dataset/CD20 \
  --marker-dir CD38=/path/to/your_filtered_patch_dataset/CD38 \
  --marker-dir CD66B=/path/to/your_filtered_patch_dataset/CD66B \
  --marker-dir FOXP3=/path/to/your_filtered_patch_dataset/FOXP3 \
  --metadata-table /path/to/your_patch_metadata.xlsx \
  --filename-column patch_filename \
  --output-dir /path/to/your_marker_SNR_results \
  --minimum-positive-ratio 0.01 \
  --kernel-size 3
```

The primary reported metric is:

```text
SNR = mean intensity of signal-positive pixels /
      standard deviation of background pixels
```

SNR is reported only for patches satisfying the effective-signal criterion because estimates from nearly blank patches are unstable.

## Metadata table

The analysis scripts accept XLSX, XLS, CSV or TSV metadata tables. The public example column names are:

```text
patch_filename
wsi_id
patient_id
```

Different column names can be supplied through the command-line options. The file extension in `patch_filename` is optional because matching is performed using filename stems.

## Reproducibility notes

- Random pairing uses an explicit seed; the default is `42`.
- Every script writes a machine-readable CSV manifest or result table.
- Metric definitions and processing parameters are written to output tables or reports.
- Source data are never modified in place.
- Failed files are logged and excluded without being silently replaced.
- Patient-level metadata should be used to construct random controls and downstream train/validation/test splits whenever available.

## Citation and licensing

Before public release, add the article citation, repository DOI and the license selected by the data owners. A permissive open-source license such as BSD-3-Clause or MIT is commonly used for research scripts, but the final choice should follow institutional policy.
