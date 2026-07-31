#!/usr/bin/env python3

"""
Unsupervised spectral classification of Sentinel-2 Level 2A imagery.

Expected inputs:
    sentinel2_spectral.tif
        Band 1: B02
        Band 2: B03
        Band 3: B04
        Band 4: B05
        Band 5: B06
        Band 6: B07
        Band 7: B08
        Band 8: B11
        Band 9: B12

    sentinel2_quality.tif
        Band 1: SCL
        Band 2: dataMask

Outputs:
    spectral_classes.tif
    pca_components.tif
    cluster_statistics.csv
    classification_model.joblib
    classification_preview.png

Class value 0 means excluded or missing data.
Valid classes are numbered from 1 to --clusters.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterator

# Avoid unrelated PROJ installations, such as PostGIS, overriding Rasterio.
os.environ.pop("PROJ_DATA", None)
os.environ.pop("PROJ_LIB", None)

import joblib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


BAND_NAMES = [
    "B02 Blue",
    "B03 Green",
    "B04 Red",
    "B05 Red edge 1",
    "B06 Red edge 2",
    "B07 Red edge 3",
    "B08 NIR",
    "B11 SWIR 1",
    "B12 SWIR 2",
]

# Sentinel-2 L2A Scene Classification Layer classes excluded by default:
#
# 0  No data
# 1  Saturated or defective
# 2  Topographic cast shadow
# 3  Cloud shadow
# 4  Vegetation
# 6  Water
# 8  Medium-probability cloud
# 9  High-probability cloud
# 10 Thin cirrus
# 11 Snow or ice
#
# Classes retained:
# 5 Bare soil / exposed ground
# 7 Unclassified
DEFAULT_EXCLUDED_SCL = {0, 1, 2, 3, 4, 6, 8, 9, 10, 11}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify Sentinel-2 reflectance into unsupervised spectral classes."
        )
    )

    parser.add_argument(
        "--spectral",
        required=True,
        help="Nine-band reflectance GeoTIFF.",
    )

    parser.add_argument(
        "--quality",
        required=True,
        help="Quality GeoTIFF containing SCL and dataMask.",
    )

    parser.add_argument(
        "--output",
        default="classification",
        help="Output directory. Default: classification",
    )

    parser.add_argument(
        "--clusters",
        type=int,
        default=12,
        help="Number of K-means classes. Default: 12",
    )

    parser.add_argument(
        "--pca-components",
        type=int,
        default=5,
        help="Number of PCA components. Default: 5",
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=500_000,
        help=(
            "Maximum number of valid pixels used to train PCA and K-means. "
            "Default: 500000"
        ),
    )

    parser.add_argument(
        "--ndvi-threshold",
        type=float,
        default=0.25,
        help=(
            "Exclude pixels with NDVI above this value. "
            "Default: 0.25"
        ),
    )

    parser.add_argument(
        "--minimum-reflectance",
        type=float,
        default=0.001,
        help=(
            "Exclude pixels whose maximum band reflectance is below this. "
            "Default: 0.001"
        ),
    )

    parser.add_argument(
        "--maximum-reflectance",
        type=float,
        default=1.5,
        help=(
            "Exclude pixels containing reflectance above this value. "
            "Default: 1.5"
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs.",
    )

    return parser.parse_args()


def validate_inputs(
    spectral: rasterio.io.DatasetReader,
    quality: rasterio.io.DatasetReader,
) -> None:
    if spectral.count != 9:
        raise ValueError(
            f"Spectral raster must have 9 bands; found {spectral.count}."
        )

    if quality.count < 2:
        raise ValueError(
            f"Quality raster must have at least 2 bands; found {quality.count}."
        )

    if spectral.width != quality.width or spectral.height != quality.height:
        raise ValueError(
            "Spectral and quality rasters have different dimensions."
        )

    if spectral.crs != quality.crs:
        raise ValueError(
            "Spectral and quality rasters have different coordinate systems."
        )

    if not spectral.transform.almost_equals(quality.transform):
        raise ValueError(
            "Spectral and quality rasters are not aligned to the same grid."
        )

def report_mask_diagnostics(
    spectral: rasterio.io.DatasetReader,
    quality: rasterio.io.DatasetReader,
    *,
    excluded_scl: set[int],
    ndvi_threshold: float,
    minimum_reflectance: float,
    maximum_reflectance: float,
) -> None:
    total = 0

    invalid_data_mask = 0
    excluded_by_scl = 0
    non_finite = 0
    too_dark = 0
    negative = 0
    too_bright = 0
    high_ndvi = 0
    final_valid = 0

    ndvi_values: list[np.ndarray] = []
    band_minima = np.full(9, np.inf, dtype=np.float64)
    band_maxima = np.full(9, -np.inf, dtype=np.float64)

    excluded_values = np.fromiter(
        excluded_scl,
        dtype=np.uint8,
    )

    for window in iter_windows(spectral):
        spectral_block = spectral.read(
            indexes=range(1, 10),
            window=window,
            out_dtype="float32",
        )

        quality_block = quality.read(
            indexes=(1, 2),
            window=window,
            out_dtype="uint8",
        )

        scl = quality_block[0]
        data_mask = quality_block[1] == 1

        total += data_mask.size

        finite = np.all(np.isfinite(spectral_block), axis=0)
        dark = np.max(spectral_block, axis=0) < minimum_reflectance
        has_negative = np.any(spectral_block < 0, axis=0)
        bright = np.any(
            spectral_block > maximum_reflectance,
            axis=0,
        )
        scl_excluded = np.isin(scl, excluded_values)

        red = spectral_block[2]
        nir = spectral_block[6]
        denominator = nir + red

        ndvi = np.full(
            red.shape,
            np.nan,
            dtype=np.float32,
        )

        np.divide(
            nir - red,
            denominator,
            out=ndvi,
            where=np.abs(denominator) > 1e-6,
        )

        ndvi_excluded = ndvi > ndvi_threshold

        valid = (
            data_mask
            & ~scl_excluded
            & finite
            & ~dark
            & ~has_negative
            & ~bright
            & ~ndvi_excluded
        )

        invalid_data_mask += int(np.count_nonzero(~data_mask))
        excluded_by_scl += int(np.count_nonzero(scl_excluded))
        non_finite += int(np.count_nonzero(~finite))
        too_dark += int(np.count_nonzero(dark))
        negative += int(np.count_nonzero(has_negative))
        too_bright += int(np.count_nonzero(bright))
        high_ndvi += int(np.count_nonzero(ndvi_excluded))
        final_valid += int(np.count_nonzero(valid))

        usable_ndvi = ndvi[data_mask & np.isfinite(ndvi)]

        if usable_ndvi.size:
            # Limit the stored sample to keep memory use small.
            ndvi_values.append(usable_ndvi[::100])

        for band_index in range(9):
            values = spectral_block[band_index]
            values = values[np.isfinite(values)]

            if values.size:
                band_minima[band_index] = min(
                    band_minima[band_index],
                    float(values.min()),
                )
                band_maxima[band_index] = max(
                    band_maxima[band_index],
                    float(values.max()),
                )

    def percentage(value: int) -> float:
        return value / total * 100 if total else 0.0

    print("\nMask diagnostics")
    print("----------------")
    print(
        f"Total pixels:                  "
        f"{total:>12,}  {percentage(total):6.2f}%"
    )
    print(
        f"dataMask != 1:                 "
        f"{invalid_data_mask:>12,}  "
        f"{percentage(invalid_data_mask):6.2f}%"
    )
    print(
        f"Excluded SCL class:            "
        f"{excluded_by_scl:>12,}  "
        f"{percentage(excluded_by_scl):6.2f}%"
    )
    print(
        f"Non-finite reflectance:        "
        f"{non_finite:>12,}  "
        f"{percentage(non_finite):6.2f}%"
    )
    print(
        f"Below minimum reflectance:     "
        f"{too_dark:>12,}  "
        f"{percentage(too_dark):6.2f}%"
    )
    print(
        f"Negative reflectance:          "
        f"{negative:>12,}  "
        f"{percentage(negative):6.2f}%"
    )
    print(
        f"Above maximum reflectance:     "
        f"{too_bright:>12,}  "
        f"{percentage(too_bright):6.2f}%"
    )
    print(
        f"NDVI > {ndvi_threshold:<5}:               "
        f"{high_ndvi:>12,}  "
        f"{percentage(high_ndvi):6.2f}%"
    )
    print(
        f"Final valid pixels:            "
        f"{final_valid:>12,}  "
        f"{percentage(final_valid):6.2f}%"
    )

    if ndvi_values:
        all_ndvi = np.concatenate(ndvi_values)

        print("\nSampled NDVI percentiles:")
        for percentile in [1, 5, 25, 50, 75, 90, 95, 99]:
            value = np.nanpercentile(
                all_ndvi,
                percentile,
            )
            print(f"  {percentile:>2}%: {value:8.4f}")

    print("\nReflectance ranges:")

    for index, band_name in enumerate(BAND_NAMES):
        print(
            f"  {band_name:<18} "
            f"{band_minima[index]:10.5f} to "
            f"{band_maxima[index]:10.5f}"
        )

def iter_windows(
    dataset: rasterio.io.DatasetReader,
) -> Iterator[Window]:
    """
    Iterate over the raster using its internal GeoTIFF block structure.
    """
    for _, window in dataset.block_windows(1):
        yield window


def make_valid_mask(
    spectral_block: np.ndarray,
    quality_block: np.ndarray,
    *,
    excluded_scl: set[int],
    ndvi_threshold: float,
    minimum_reflectance: float,
    maximum_reflectance: float,
) -> np.ndarray:
    """
    Return a two-dimensional mask of pixels suitable for classification.

    spectral_block shape:
        bands, rows, columns

    quality_block shape:
        bands, rows, columns
    """
    scl = quality_block[0]
    data_mask = quality_block[1] == 1

    valid = data_mask.copy()

    valid &= ~np.isin(
        scl,
        np.fromiter(excluded_scl, dtype=np.uint8),
    )

    valid &= np.all(np.isfinite(spectral_block), axis=0)
    valid &= np.max(spectral_block, axis=0) >= minimum_reflectance
    valid &= np.all(spectral_block <= maximum_reflectance, axis=0)
    valid &= np.all(spectral_block >= 0, axis=0)

    # Band indices are zero-based here:
    # B04 Red = 2
    # B08 NIR = 6
    red = spectral_block[2]
    nir = spectral_block[6]

    denominator = nir + red

    ndvi = np.zeros_like(red, dtype=np.float32)

    np.divide(
        nir - red,
        denominator,
        out=ndvi,
        where=np.abs(denominator) > 1e-6,
    )

    valid &= ndvi <= ndvi_threshold

    return valid


def sample_training_pixels(
    *,
    spectral: rasterio.io.DatasetReader,
    quality: rasterio.io.DatasetReader,
    sample_size: int,
    rng: np.random.Generator,
    excluded_scl: set[int],
    ndvi_threshold: float,
    minimum_reflectance: float,
    maximum_reflectance: float,
) -> np.ndarray:
    """
    Collect a spatially distributed random sample without loading the full
    raster into memory.
    """
    windows = list(iter_windows(spectral))

    if not windows:
        raise RuntimeError("The spectral raster contains no readable blocks.")

    target_per_window = max(
        1,
        math.ceil(sample_size / len(windows)),
    )

    samples: list[np.ndarray] = []

    for number, window in enumerate(windows, start=1):
        spectral_block = spectral.read(
            indexes=range(1, 10),
            window=window,
            out_dtype="float32",
        )

        quality_block = quality.read(
            indexes=(1, 2),
            window=window,
            out_dtype="uint8",
        )

        valid = make_valid_mask(
            spectral_block,
            quality_block,
            excluded_scl=excluded_scl,
            ndvi_threshold=ndvi_threshold,
            minimum_reflectance=minimum_reflectance,
            maximum_reflectance=maximum_reflectance,
        )

        pixels = np.moveaxis(spectral_block, 0, -1)[valid]

        if pixels.shape[0] == 0:
            continue

        number_to_take = min(target_per_window, pixels.shape[0])

        indices = rng.choice(
            pixels.shape[0],
            size=number_to_take,
            replace=False,
        )

        samples.append(pixels[indices])

        if number % 100 == 0 or number == len(windows):
            collected = sum(item.shape[0] for item in samples)

            print(
                f"Sampling block {number}/{len(windows)}; "
                f"collected {collected:,} pixels..."
            )

    if not samples:
        raise RuntimeError(
            "No valid training pixels remained after masking."
        )

    sample = np.vstack(samples)

    if sample.shape[0] > sample_size:
        indices = rng.choice(
            sample.shape[0],
            size=sample_size,
            replace=False,
        )
        sample = sample[indices]

    return sample.astype(np.float32, copy=False)


def fit_models(
    sample: np.ndarray,
    *,
    clusters: int,
    pca_components: int,
    seed: int,
) -> tuple[StandardScaler, PCA, MiniBatchKMeans, np.ndarray]:
    print(f"\nTraining on {sample.shape[0]:,} sampled pixels...")

    scaler = StandardScaler()
    standardized = scaler.fit_transform(sample)

    pca = PCA(
        n_components=pca_components,
        svd_solver="randomized",
        random_state=seed,
    )

    principal_components = pca.fit_transform(standardized)

    print("\nPCA explained variance:")
    cumulative = 0.0

    for index, variance in enumerate(
        pca.explained_variance_ratio_,
        start=1,
    ):
        cumulative += float(variance)

        print(
            f"  PC{index}: {variance * 100:6.2f}% "
            f"(cumulative {cumulative * 100:6.2f}%)"
        )

    kmeans = MiniBatchKMeans(
        n_clusters=clusters,
        batch_size=8192,
        n_init=10,
        random_state=seed,
        reassignment_ratio=0.01,
    )

    kmeans.fit(principal_components)

    return scaler, pca, kmeans, principal_components


def prepare_output(
    path: Path,
    source: rasterio.io.DatasetReader,
    *,
    count: int,
    dtype: str,
    nodata: int | float | None,
) -> rasterio.io.DatasetWriter:
    profile = source.profile.copy()

    profile.update(
        driver="GTiff",
        count=count,
        dtype=dtype,
        nodata=nodata,
        compress="DEFLATE",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        bigtiff="IF_SAFER",
    )

    if dtype.startswith("float"):
        profile["predictor"] = 3
    else:
        profile["predictor"] = 2

    return rasterio.open(path, "w", **profile)


def classify_raster(
    *,
    spectral: rasterio.io.DatasetReader,
    quality: rasterio.io.DatasetReader,
    class_path: Path,
    pca_path: Path,
    scaler: StandardScaler,
    pca: PCA,
    kmeans: MiniBatchKMeans,
    excluded_scl: set[int],
    ndvi_threshold: float,
    minimum_reflectance: float,
    maximum_reflectance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Classify every valid pixel and collect per-class reflectance statistics.
    """
    number_of_classes = kmeans.n_clusters
    number_of_components = pca.n_components_

    class_counts = np.zeros(number_of_classes, dtype=np.int64)

    class_band_sums = np.zeros(
        (number_of_classes, len(BAND_NAMES)),
        dtype=np.float64,
    )

    windows = list(iter_windows(spectral))

    with prepare_output(
        class_path,
        spectral,
        count=1,
        dtype="uint16",
        nodata=0,
    ) as class_output, prepare_output(
        pca_path,
        spectral,
        count=number_of_components,
        dtype="float32",
        nodata=np.nan,
    ) as pca_output:

        class_output.set_band_description(
            1,
            "Unsupervised spectral class",
        )

        for component_number in range(1, number_of_components + 1):
            pca_output.set_band_description(
                component_number,
                f"Principal component {component_number}",
            )

        class_output.update_tags(
            classification="MiniBatch K-means",
            class_zero="Excluded or missing data",
            number_of_classes=number_of_classes,
        )

        pca_output.update_tags(
            transformation="PCA of standardized reflectance bands",
            explained_variance_ratio=json.dumps(
                pca.explained_variance_ratio_.tolist()
            ),
        )

        for number, window in enumerate(windows, start=1):
            spectral_block = spectral.read(
                indexes=range(1, 10),
                window=window,
                out_dtype="float32",
            )

            quality_block = quality.read(
                indexes=(1, 2),
                window=window,
                out_dtype="uint8",
            )

            valid = make_valid_mask(
                spectral_block,
                quality_block,
                excluded_scl=excluded_scl,
                ndvi_threshold=ndvi_threshold,
                minimum_reflectance=minimum_reflectance,
                maximum_reflectance=maximum_reflectance,
            )

            rows = int(window.height)
            columns = int(window.width)

            class_block = np.zeros(
                (rows, columns),
                dtype=np.uint16,
            )

            pca_block = np.full(
                (number_of_components, rows, columns),
                np.nan,
                dtype=np.float32,
            )

            if np.any(valid):
                pixels = np.moveaxis(
                    spectral_block,
                    0,
                    -1,
                )[valid]

                standardized = scaler.transform(pixels)
                components = pca.transform(standardized)

                # Add one so that class zero remains reserved for nodata.
                labels_zero_based = kmeans.predict(components)
                labels = labels_zero_based + 1

                class_block[valid] = labels.astype(np.uint16)

                pca_pixels = np.moveaxis(pca_block, 0, -1)
                pca_pixels[valid] = components.astype(np.float32)

                counts = np.bincount(
                    labels_zero_based,
                    minlength=number_of_classes,
                )

                class_counts += counts

                for class_index in range(number_of_classes):
                    class_mask = labels_zero_based == class_index

                    if not np.any(class_mask):
                        continue

                    class_band_sums[class_index] += pixels[
                        class_mask
                    ].sum(axis=0, dtype=np.float64)

            class_output.write(
                class_block,
                indexes=1,
                window=window,
            )

            pca_output.write(
                pca_block,
                window=window,
            )

            if number % 100 == 0 or number == len(windows):
                print(
                    f"Classifying block {number}/{len(windows)}..."
                )

    return class_counts, class_band_sums


def write_cluster_statistics(
    *,
    path: Path,
    class_counts: np.ndarray,
    class_band_sums: np.ndarray,
    pixel_area_square_metres: float,
) -> None:
    total_classified = int(class_counts.sum())

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "class",
                "pixel_count",
                "area_km2",
                "percent_of_classified_area",
                *[
                    f"mean_{name.split()[0]}"
                    for name in BAND_NAMES
                ],
            ]
        )

        for class_index, count in enumerate(class_counts):
            class_number = class_index + 1

            if count > 0:
                means = class_band_sums[class_index] / count
            else:
                means = np.full(len(BAND_NAMES), np.nan)

            area_km2 = (
                count * pixel_area_square_metres / 1_000_000
            )

            percentage = (
                count / total_classified * 100
                if total_classified
                else 0
            )

            writer.writerow(
                [
                    class_number,
                    int(count),
                    area_km2,
                    percentage,
                    *means.tolist(),
                ]
            )


def create_preview(
    *,
    class_path: Path,
    output_path: Path,
    maximum_dimension: int = 1800,
) -> None:
    with rasterio.open(class_path) as source:
        scale = max(
            source.width / maximum_dimension,
            source.height / maximum_dimension,
            1,
        )

        width = max(1, round(source.width / scale))
        height = max(1, round(source.height / scale))

        classes = source.read(
            indexes=(1,),
            out_shape=(1, height, width),
            resampling=Resampling.nearest,
        )[0]

    masked = np.ma.masked_equal(classes, 0)

    figure, axis = plt.subplots(figsize=(12, 9))

    image = axis.imshow(
        masked,
        interpolation="nearest",
    )

    axis.set_title("Unsupervised Sentinel-2 spectral classes")
    axis.set_axis_off()

    colorbar = figure.colorbar(
        image,
        ax=axis,
        shrink=0.75,
    )
    colorbar.set_label("Class")

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> int:
    args = parse_arguments()

    if args.clusters < 2:
        raise ValueError("--clusters must be at least 2.")

    if not 1 <= args.pca_components <= 9:
        raise ValueError(
            "--pca-components must be between 1 and 9."
        )

    if args.pca_components > args.clusters:
        print(
            "Note: the number of PCA components is greater than the "
            "number of clusters. This is valid, but unusual.",
            file=sys.stderr,
        )

    if args.sample_size < args.clusters:
        raise ValueError(
            "--sample-size must be at least as large as --clusters."
        )

    spectral_path = Path(args.spectral)
    quality_path = Path(args.quality)
    output_directory = Path(args.output)

    if not spectral_path.exists():
        raise FileNotFoundError(spectral_path)

    if not quality_path.exists():
        raise FileNotFoundError(quality_path)

    output_directory.mkdir(parents=True, exist_ok=True)

    class_path = output_directory / "spectral_classes.tif"
    pca_path = output_directory / "pca_components.tif"
    statistics_path = output_directory / "cluster_statistics.csv"
    model_path = output_directory / "classification_model.joblib"
    preview_path = output_directory / "classification_preview.png"

    outputs = [
        class_path,
        pca_path,
        statistics_path,
        model_path,
        preview_path,
    ]

    existing = [path for path in outputs if path.exists()]

    if existing and not args.overwrite:
        names = "\n".join(f"  {path}" for path in existing)

        raise FileExistsError(
            "Output files already exist:\n"
            f"{names}\n"
            "Use --overwrite to replace them."
        )

    if args.overwrite:
        for path in existing:
            path.unlink()

    rng = np.random.default_rng(args.seed)

    with rasterio.open(spectral_path) as spectral, rasterio.open(
        quality_path
    ) as quality:
        validate_inputs(spectral, quality)

        report_mask_diagnostics(
            spectral,
            quality,
            excluded_scl=DEFAULT_EXCLUDED_SCL,
            ndvi_threshold=args.ndvi_threshold,
            minimum_reflectance=args.minimum_reflectance,
            maximum_reflectance=args.maximum_reflectance,
        )

        print(f"Raster size: {spectral.width:,} × {spectral.height:,}")
        print(f"Coordinate system: {spectral.crs}")
        print(f"Clusters: {args.clusters}")
        print(f"PCA components: {args.pca_components}")
        print(f"Maximum training sample: {args.sample_size:,}")
        print(f"NDVI exclusion threshold: {args.ndvi_threshold}")

        sample = sample_training_pixels(
            spectral=spectral,
            quality=quality,
            sample_size=args.sample_size,
            rng=rng,
            excluded_scl=DEFAULT_EXCLUDED_SCL,
            ndvi_threshold=args.ndvi_threshold,
            minimum_reflectance=args.minimum_reflectance,
            maximum_reflectance=args.maximum_reflectance,
        )

        print(f"\nFinal sample size: {sample.shape[0]:,} pixels")

        scaler, pca, kmeans, _ = fit_models(
            sample,
            clusters=args.clusters,
            pca_components=args.pca_components,
            seed=args.seed,
        )

        joblib.dump(
            {
                "band_names": BAND_NAMES,
                "excluded_scl_classes": sorted(DEFAULT_EXCLUDED_SCL),
                "ndvi_threshold": args.ndvi_threshold,
                "minimum_reflectance": args.minimum_reflectance,
                "maximum_reflectance": args.maximum_reflectance,
                "scaler": scaler,
                "pca": pca,
                "kmeans": kmeans,
            },
            model_path,
        )

        print(f"\nSaved model: {model_path}")
        print("\nClassifying full raster...")

        class_counts, class_band_sums = classify_raster(
            spectral=spectral,
            quality=quality,
            class_path=class_path,
            pca_path=pca_path,
            scaler=scaler,
            pca=pca,
            kmeans=kmeans,
            excluded_scl=DEFAULT_EXCLUDED_SCL,
            ndvi_threshold=args.ndvi_threshold,
            minimum_reflectance=args.minimum_reflectance,
            maximum_reflectance=args.maximum_reflectance,
        )

        pixel_area = abs(
            spectral.transform.a * spectral.transform.e
        )

    write_cluster_statistics(
        path=statistics_path,
        class_counts=class_counts,
        class_band_sums=class_band_sums,
        pixel_area_square_metres=pixel_area,
    )

    create_preview(
        class_path=class_path,
        output_path=preview_path,
    )

    total_classified = int(class_counts.sum())

    print("\nClassification complete.")
    print(f"Classified pixels: {total_classified:,}")
    print(f"Classes: {class_path}")
    print(f"PCA components: {pca_path}")
    print(f"Cluster statistics: {statistics_path}")
    print(f"Model: {model_path}")
    print(f"Preview: {preview_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"\nError: {error}", file=sys.stderr)
        raise SystemExit(1)