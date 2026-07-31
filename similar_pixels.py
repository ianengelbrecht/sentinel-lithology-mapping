#!/usr/bin/env python3

"""
Find pixels in a PCA raster that are spectrally similar to reference samples.

Intended for finding potentially suitable habitats based on known species occurrence. 

Inputs
------
1. A multiband PCA GeoTIFF.
2. A CSV containing PCA values sampled from reference points.

Outputs
-------
mahalanobis_distance.tif
    Mahalanobis distance from the reference sample distribution.
    Lower values mean greater similarity.

similarity_score.tif
    Similarity score derived from Mahalanobis distance.
    Values range from 0 to 1.
    Higher values mean greater similarity.

reference_samples_cleaned.csv
    Valid reference rows after removal of missing values and exact duplicates.

reference_signature.json
    Mean PCA signature, covariance matrix, column names and sample statistics.

Notes
-----
The similarity score is:

    similarity = exp(-0.5 * distance_squared)

This gives a convenient 0-1 display surface, but the Mahalanobis distance
raster remains the more fundamental result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterator

# Prevent unrelated PROJ installations, such as PostGIS, from overriding
# Rasterio's bundled PROJ configuration.
os.environ.pop("PROJ_DATA", None)
os.environ.pop("PROJ_LIB", None)

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.covariance import LedoitWolf


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create Mahalanobis-distance and similarity rasters from "
            "sampled PCA values."
        )
    )

    parser.add_argument(
        "--pca",
        required=True,
        help="Multiband PCA GeoTIFF.",
    )

    parser.add_argument(
        "--samples",
        required=True,
        help="CSV containing sampled PCA values.",
    )

    parser.add_argument(
        "--output",
        default="similarity_output",
        help="Output directory. Default: similarity_output",
    )

    parser.add_argument(
        "--columns",
        nargs="+",
        default=None,
        help=(
            "CSV columns corresponding to PCA bands, in raster-band order. "
            "Example: --columns PC1 PC2 PC3 PC4 PC5. "
            "If omitted, the script attempts to detect them automatically."
        ),
    )

    parser.add_argument(
        "--round-dedup",
        type=int,
        default=None,
        help=(
            "Optionally round PCA values to this many decimal places before "
            "removing duplicate rows. By default, only exactly identical rows "
            "are removed."
        ),
    )

    parser.add_argument(
        "--maximum-distance",
        type=float,
        default=None,
        help=(
            "Optional maximum Mahalanobis distance. Pixels beyond this value "
            "are written as nodata. By default all valid pixels are retained."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files.",
    )

    return parser.parse_args()


def iter_windows(
    dataset: rasterio.io.DatasetReader,
) -> Iterator[Window]:
    for _, window in dataset.block_windows(1):
        yield window


def normalise_column_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
    )


def detect_pca_columns(
    dataframe: pd.DataFrame,
    number_of_bands: int,
) -> list[str]:
    """
    Attempt to identify PCA columns from common QGIS field names.

    Recognised examples include:
        PC1
        pc_1
        PCA1
        pca_1
        Band 1
        band_1
        SAMPLE_1
        sample_1
    """
    normalised = {
        normalise_column_name(column): column
        for column in dataframe.columns
    }

    detected: list[str] = []

    for band_number in range(1, number_of_bands + 1):
        candidates = [
            f"pc{band_number}",
            f"pca{band_number}",
            f"band{band_number}",
            f"sample{band_number}",
            f"raster{band_number}",
        ]

        matching_column = None

        for candidate in candidates:
            if candidate in normalised:
                matching_column = normalised[candidate]
                break

        if matching_column is None:
            break

        detected.append(matching_column)

    if len(detected) == number_of_bands:
        return detected

    raise ValueError(
        "Could not automatically identify PCA columns in the CSV.\n"
        f"The PCA raster contains {number_of_bands} bands.\n"
        f"Available CSV columns are:\n  {list(dataframe.columns)}\n\n"
        "Specify the columns explicitly, for example:\n"
        "  --columns PC1 PC2 PC3 PC4 PC5"
    )


def load_reference_samples(
    *,
    csv_path: Path,
    number_of_bands: int,
    requested_columns: list[str] | None,
    round_dedup: int | None,
) -> tuple[pd.DataFrame, np.ndarray, list[str], dict]:
    dataframe = pd.read_csv(csv_path)

    if dataframe.empty:
        raise ValueError("The sample CSV contains no rows.")

    if requested_columns:
        missing = [
            column
            for column in requested_columns
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                "The following requested CSV columns were not found: "
                f"{missing}\n"
                f"Available columns: {list(dataframe.columns)}"
            )

        columns = requested_columns
    else:
        columns = detect_pca_columns(
            dataframe,
            number_of_bands,
        )

    if len(columns) != number_of_bands:
        raise ValueError(
            f"The PCA raster has {number_of_bands} bands, but "
            f"{len(columns)} CSV columns were supplied."
        )

    selected = dataframe.loc[:, columns].copy()

    original_rows = len(selected)

    # Force the selected columns to numeric. Any non-numeric values become NaN.
    for column in columns:
        selected[column] = pd.to_numeric(
            selected[column],
            errors="coerce",
        )

    selected = selected.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    selected = selected.dropna(axis=0, how="any")

    rows_after_invalid_removal = len(selected)

    dedup_source = selected

    if round_dedup is not None:
        dedup_source = selected.round(round_dedup)

    duplicate_mask = dedup_source.duplicated(
        subset=columns,
        keep="first",
    )

    duplicate_rows_removed = int(duplicate_mask.sum())

    selected = selected.loc[~duplicate_mask].copy()
    selected = selected.reset_index(drop=True)

    values = selected.to_numpy(dtype=np.float64)

    statistics = {
        "original_rows": original_rows,
        "invalid_rows_removed": (
            original_rows - rows_after_invalid_removal
        ),
        "duplicate_rows_removed": duplicate_rows_removed,
        "final_unique_rows": len(selected),
        "rounding_used_for_duplicate_detection": round_dedup,
    }

    if values.shape[0] < 2:
        raise ValueError(
            "At least two unique, valid sample rows are required."
        )

    if values.shape[0] <= number_of_bands:
        print(
            "\nWarning: the number of unique reference rows is not greater "
            "than the number of PCA bands.\n"
            "The regularized covariance estimator can still operate, but "
            "more reference pixels would give a more reliable habitat "
            "signature.\n",
            file=sys.stderr,
        )

    return selected, values, columns, statistics


def validate_raster(
    source: rasterio.io.DatasetReader,
) -> None:
    if source.count < 1:
        raise ValueError("The PCA raster contains no bands.")

    if source.crs is None:
        raise ValueError("The PCA raster has no coordinate reference system.")

    if source.width < 1 or source.height < 1:
        raise ValueError("The PCA raster has invalid dimensions.")


def fit_reference_distribution(
    samples: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, LedoitWolf]:
    """
    Estimate a regularized covariance matrix and its inverse.

    Ledoit-Wolf shrinkage is more stable than a normal sample covariance
    when the number of reference samples is small.
    """
    estimator = LedoitWolf(
        assume_centered=False,
    )

    estimator.fit(samples)

    mean = estimator.location_.astype(np.float64)
    covariance = estimator.covariance_.astype(np.float64)
    precision = estimator.precision_.astype(np.float64)

    return mean, covariance, precision, estimator


def prepare_output_profile(
    source: rasterio.io.DatasetReader,
) -> dict:
    profile = source.profile.copy()

    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=np.nan,
        compress="DEFLATE",
        predictor=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        bigtiff="IF_SAFER",
    )

    return profile


def calculate_mahalanobis_squared(
    values: np.ndarray,
    mean: np.ndarray,
    precision: np.ndarray,
) -> np.ndarray:
    """
    Calculate squared Mahalanobis distances.

    values shape:
        pixels × PCA bands
    """
    differences = values - mean

    distances_squared = np.einsum(
        "ij,jk,ik->i",
        differences,
        precision,
        differences,
        optimize=True,
    )

    # Minor negative values can occur due to floating-point rounding.
    np.maximum(
        distances_squared,
        0.0,
        out=distances_squared,
    )

    return distances_squared


def create_similarity_rasters(
    *,
    pca_path: Path,
    distance_path: Path,
    similarity_path: Path,
    mean: np.ndarray,
    precision: np.ndarray,
    maximum_distance: float | None,
) -> dict:
    total_pixels = 0
    valid_pixels = 0
    retained_pixels = 0

    minimum_distance = np.inf
    maximum_observed_distance = -np.inf

    with rasterio.open(pca_path) as source:
        profile = prepare_output_profile(source)

        with rasterio.open(
            distance_path,
            "w",
            **profile,
        ) as distance_output, rasterio.open(
            similarity_path,
            "w",
            **profile,
        ) as similarity_output:

            distance_output.set_band_description(
                1,
                "Mahalanobis distance from reference PCA signature",
            )

            similarity_output.set_band_description(
                1,
                "Similarity to reference PCA signature",
            )

            distance_output.update_tags(
                measure="Mahalanobis distance",
                lower_values="More similar",
            )

            similarity_output.update_tags(
                formula="exp(-0.5 * squared Mahalanobis distance)",
                range="0 to 1",
                higher_values="More similar",
            )

            windows = list(iter_windows(source))

            for block_number, window in enumerate(
                windows,
                start=1,
            ):
                pca_block = source.read(
                    window=window,
                    out_dtype="float64",
                )

                rows = int(window.height)
                columns = int(window.width)

                total_pixels += rows * columns

                valid = np.all(
                    np.isfinite(pca_block),
                    axis=0,
                )

                distance_block = np.full(
                    (rows, columns),
                    np.nan,
                    dtype=np.float32,
                )

                similarity_block = np.full(
                    (rows, columns),
                    np.nan,
                    dtype=np.float32,
                )

                if np.any(valid):
                    pixel_values = np.moveaxis(
                        pca_block,
                        0,
                        -1,
                    )[valid]

                    distances_squared = (
                        calculate_mahalanobis_squared(
                            pixel_values,
                            mean,
                            precision,
                        )
                    )

                    distances = np.sqrt(
                        distances_squared,
                    )

                    similarities = np.exp(
                        -0.5 * distances_squared,
                    )

                    valid_pixels += distances.size

                    if distances.size:
                        minimum_distance = min(
                            minimum_distance,
                            float(np.min(distances)),
                        )

                        maximum_observed_distance = max(
                            maximum_observed_distance,
                            float(np.max(distances)),
                        )

                    if maximum_distance is not None:
                        retained = distances <= maximum_distance
                    else:
                        retained = np.ones(
                            distances.shape,
                            dtype=bool,
                        )

                    retained_pixels += int(
                        np.count_nonzero(retained)
                    )

                    distance_values = np.full(
                        distances.shape,
                        np.nan,
                        dtype=np.float32,
                    )

                    similarity_values = np.full(
                        similarities.shape,
                        np.nan,
                        dtype=np.float32,
                    )

                    distance_values[retained] = distances[
                        retained
                    ].astype(np.float32)

                    similarity_values[retained] = similarities[
                        retained
                    ].astype(np.float32)

                    distance_block[valid] = distance_values
                    similarity_block[valid] = similarity_values

                distance_output.write(
                    distance_block,
                    indexes=1,
                    window=window,
                )

                similarity_output.write(
                    similarity_block,
                    indexes=1,
                    window=window,
                )

                if (
                    block_number % 100 == 0
                    or block_number == len(windows)
                ):
                    print(
                        f"Processing block "
                        f"{block_number}/{len(windows)}..."
                    )

    return {
        "total_pixels": total_pixels,
        "valid_pca_pixels": valid_pixels,
        "retained_pixels": retained_pixels,
        "minimum_observed_distance": (
            float(minimum_distance)
            if np.isfinite(minimum_distance)
            else None
        ),
        "maximum_observed_distance": (
            float(maximum_observed_distance)
            if np.isfinite(maximum_observed_distance)
            else None
        ),
        "maximum_distance_filter": maximum_distance,
    }


def save_signature_metadata(
    *,
    path: Path,
    pca_path: Path,
    sample_csv_path: Path,
    columns: list[str],
    samples: np.ndarray,
    mean: np.ndarray,
    covariance: np.ndarray,
    precision: np.ndarray,
    sample_statistics: dict,
    raster_statistics: dict,
    shrinkage: float,
) -> None:
    metadata = {
        "pca_raster": str(pca_path),
        "sample_csv": str(sample_csv_path),
        "pca_columns": columns,
        "number_of_pca_components": len(columns),
        "sample_statistics": sample_statistics,
        "reference_mean": mean.tolist(),
        "reference_standard_deviation": (
            np.sqrt(np.diag(covariance)).tolist()
        ),
        "covariance_matrix": covariance.tolist(),
        "precision_matrix": precision.tolist(),
        "covariance_estimator": "LedoitWolf",
        "ledoit_wolf_shrinkage": float(shrinkage),
        "raster_statistics": raster_statistics,
        "distance_measure": "Mahalanobis distance",
        "similarity_formula": (
            "exp(-0.5 * squared Mahalanobis distance)"
        ),
    }

    path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_arguments()

    pca_path = Path(args.pca)
    sample_path = Path(args.samples)
    output_directory = Path(args.output)

    if not pca_path.exists():
        raise FileNotFoundError(pca_path)

    if not sample_path.exists():
        raise FileNotFoundError(sample_path)

    if args.maximum_distance is not None:
        if args.maximum_distance <= 0:
            raise ValueError(
                "--maximum-distance must be greater than zero."
            )

    if args.round_dedup is not None:
        if args.round_dedup < 0:
            raise ValueError(
                "--round-dedup must be zero or greater."
            )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    distance_path = (
        output_directory / "mahalanobis_distance.tif"
    )
    similarity_path = (
        output_directory / "similarity_score.tif"
    )
    cleaned_samples_path = (
        output_directory / "reference_samples_cleaned.csv"
    )
    metadata_path = (
        output_directory / "reference_signature.json"
    )

    output_paths = [
        distance_path,
        similarity_path,
        cleaned_samples_path,
        metadata_path,
    ]

    existing = [
        path
        for path in output_paths
        if path.exists()
    ]

    if existing and not args.overwrite:
        names = "\n".join(
            f"  {path}"
            for path in existing
        )

        raise FileExistsError(
            "Output files already exist:\n"
            f"{names}\n"
            "Use --overwrite to replace them."
        )

    if args.overwrite:
        for path in existing:
            path.unlink()

    with rasterio.open(pca_path) as source:
        validate_raster(source)
        number_of_bands = source.count

        print(
            f"PCA raster: {source.width:,} × "
            f"{source.height:,} pixels"
        )
        print(f"PCA components: {number_of_bands}")
        print(f"Coordinate system: {source.crs}")

    (
        cleaned_samples,
        sample_values,
        columns,
        sample_statistics,
    ) = load_reference_samples(
        csv_path=sample_path,
        number_of_bands=number_of_bands,
        requested_columns=args.columns,
        round_dedup=args.round_dedup,
    )

    cleaned_samples.to_csv(
        cleaned_samples_path,
        index=False,
    )

    print("\nReference sample preparation")
    print("----------------------------")
    print(
        f"Original CSV rows:       "
        f"{sample_statistics['original_rows']:,}"
    )
    print(
        f"Invalid rows removed:    "
        f"{sample_statistics['invalid_rows_removed']:,}"
    )
    print(
        f"Duplicate rows removed:  "
        f"{sample_statistics['duplicate_rows_removed']:,}"
    )
    print(
        f"Final unique rows:       "
        f"{sample_statistics['final_unique_rows']:,}"
    )
    print(f"PCA columns:             {columns}")

    mean, covariance, precision, estimator = (
        fit_reference_distribution(
            sample_values,
        )
    )

    print("\nReference PCA mean")
    print("------------------")

    for column, value in zip(
        columns,
        mean,
        strict=True,
    ):
        print(f"{column:<20} {value:12.6f}")

    print(
        f"\nLedoit-Wolf shrinkage: "
        f"{estimator.shrinkage_:.6f}"
    )

    print("\nCreating similarity rasters...")

    raster_statistics = create_similarity_rasters(
        pca_path=pca_path,
        distance_path=distance_path,
        similarity_path=similarity_path,
        mean=mean,
        precision=precision,
        maximum_distance=args.maximum_distance,
    )

    save_signature_metadata(
        path=metadata_path,
        pca_path=pca_path,
        sample_csv_path=sample_path,
        columns=columns,
        samples=sample_values,
        mean=mean,
        covariance=covariance,
        precision=precision,
        sample_statistics=sample_statistics,
        raster_statistics=raster_statistics,
        shrinkage=estimator.shrinkage_,
    )

    print("\nComplete")
    print("--------")
    print(
        f"Valid PCA pixels:       "
        f"{raster_statistics['valid_pca_pixels']:,}"
    )
    print(
        f"Retained pixels:        "
        f"{raster_statistics['retained_pixels']:,}"
    )
    print(f"Distance raster:        {distance_path}")
    print(f"Similarity raster:      {similarity_path}")
    print(f"Cleaned samples:        {cleaned_samples_path}")
    print(f"Reference metadata:     {metadata_path}")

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