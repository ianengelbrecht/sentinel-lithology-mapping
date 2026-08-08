#!/usr/bin/env python3

"""
Select a ranked candidate from a previous search_sentinel2.py run and
download its full-resolution Sentinel-2 Level 2A imagery.

Adjacent-tile scenes from the same overpass, captured seconds apart, are
mosaicked together, so an AOI spanning a Sentinel-2 tile boundary is
downloaded as a single combined product.

Reads:
    candidates.csv
    search_parameters.json

Outputs:
    sentinel2_spectral.tif
    sentinel2_quality.tif
    metadata.json

Spectral band order:
    1  B02  Blue
    2  B03  Green
    3  B04  Red
    4  B05  Red edge 1
    5  B06  Red edge 2
    6  B07  Red edge 3
    7  B08  NIR
    8  B11  SWIR 1
    9  B12  SWIR 2

Quality band order:
    1  SCL
    2  dataMask
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sentinel2_common import (
    Candidate,
    download_acquisition,
    load_candidates_csv,
    load_config,
    load_search_parameters,
    make_collection,
    print_candidates,
    save_metadata,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a candidate from a previous search_sentinel2.py run and "
            "download its Sentinel-2 L2A imagery."
        )
    )

    parser.add_argument(
        "--output",
        default="sentinel2_download",
        help=(
            "Directory containing candidates.csv and search_parameters.json "
            "produced by search_sentinel2.py. Default: sentinel2_download"
        ),
    )

    parser.add_argument(
        "--select",
        type=int,
        default=None,
        help=(
            "Select a ranked candidate non-interactively, using its displayed "
            "number. Candidate numbering starts at 1."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output GeoTIFFs.",
    )

    return parser.parse_args()


def choose_candidate(
    candidates: list[Candidate],
    selected_number: int | None,
) -> Candidate:
    if selected_number is not None:
        if not 1 <= selected_number <= len(candidates):
            raise ValueError(
                f"--select must be between 1 and {len(candidates)}."
            )

        return candidates[selected_number - 1]

    while True:
        raw_value = input(
            "\nEnter the number of the acquisition to download "
            "[default 1]: "
        ).strip()

        if not raw_value:
            return candidates[0]

        try:
            number = int(raw_value)
        except ValueError:
            print("Please enter a whole number.")
            continue

        if 1 <= number <= len(candidates):
            return candidates[number - 1]

        print(f"Please enter a number from 1 to {len(candidates)}.")


def main() -> int:
    args = parse_arguments()

    output_directory = Path(args.output)

    parameters = load_search_parameters(
        output_directory / "search_parameters.json"
    )
    candidates = load_candidates_csv(output_directory / "candidates.csv")

    area = parameters["area_of_interest_wgs84"]
    wgs84_bounds = (
        area["west"],
        area["south"],
        area["east"],
        area["north"],
    )
    search_period = parameters["search_period"]
    resolution = parameters["resolution_metres"]
    tile_size = parameters["tile_size"]

    print_candidates(candidates)

    selected = choose_candidate(candidates, args.select)

    print()
    print(
        "Selected acquisition: "
        f"{selected.datetime.strftime('%Y-%m-%d %H:%M:%S')} UTC"
    )

    if selected.local_cloud_percent is not None:
        print(
            "Estimated cloud/snow over AOI: "
            f"{selected.local_cloud_percent:.2f}%"
        )

    config = load_config()
    collection = make_collection(config)

    download_metadata = download_acquisition(
        candidate=selected,
        wgs84_bounds=wgs84_bounds,
        output_directory=output_directory,
        config=config,
        collection=collection,
        resolution=resolution,
        tile_size=tile_size,
        overwrite=args.overwrite,
    )

    metadata_path = output_directory / "metadata.json"

    save_metadata(
        path=metadata_path,
        candidate=selected,
        wgs84_bounds=wgs84_bounds,
        start_date=search_period["start"],
        end_date=search_period["end"],
        download_metadata=download_metadata,
    )

    print()
    print("Download complete.")
    print(f"Metadata: {metadata_path}")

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
