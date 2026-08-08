#!/usr/bin/env python3

"""
Search for Sentinel-2 Level 2A acquisitions over a bounding box, rank them
by cloud cover within the AOI, and save previews and a candidate table.

Adjacent-tile scenes from the same overpass, captured seconds apart, are
combined into one candidate, so an AOI spanning a Sentinel-2 tile boundary is
represented (and later downloaded) as a single combined product.

Run download_sentinel2.py afterwards to pick a candidate and download it.

Outputs:
    candidates.csv
    previews/*.jpg
    search_parameters.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sentinelhub import BBox, CRS, DataCollection, SentinelHubCatalog, SHConfig

from sentinel2_common import (
    Candidate,
    PREVIEW_EVALSCRIPT,
    SCL_EVALSCRIPT,
    calculate_local_cloud,
    dimensions_for_bbox,
    group_catalogue_items,
    group_time_interval,
    load_config,
    make_collection,
    normalise_datetime,
    parse_date,
    print_candidates,
    request_data,
    save_candidates_csv,
    save_search_parameters,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search for Sentinel-2 L2A acquisitions over a bounding box and "
            "save ranked previews and a candidate table."
        )
    )

    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("SOUTH", "WEST", "NORTH", "EAST"),
        help=(
            "Area of interest in WGS84 longitude/latitude. "
            "Order: south west north east."
        ),
    )

    parser.add_argument(
        "--start",
        required=True,
        help="Beginning of the search period, as YYYY-MM-DD.",
    )

    parser.add_argument(
        "--end",
        required=True,
        help="End of the search period, as YYYY-MM-DD.",
    )

    parser.add_argument(
        "--output",
        default="sentinel2_download",
        help="Output directory. Default: sentinel2_download",
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=10.0,
        help=(
            "Output pixel size in metres, used later by download_sentinel2.py. "
            "Default: 10"
        ),
    )

    parser.add_argument(
        "--catalogue-cloud-limit",
        type=float,
        default=50.0,
        help=(
            "Initial full-product cloud-cover filter. "
            "Local AOI cloud cover is calculated afterwards. Default: 50"
        ),
    )

    parser.add_argument(
        "--max-candidates",
        type=int,
        default=15,
        help=(
            "Maximum number of acquisitions for which previews and local "
            "cloud statistics are generated. Default: 15"
        ),
    )

    parser.add_argument(
        "--preview-resolution",
        type=float,
        default=120.0,
        help="Approximate preview and cloud-assessment resolution in metres.",
    )

    parser.add_argument(
        "--tile-size",
        type=int,
        default=2400,
        help=(
            "Maximum tile width and height in pixels, used later by "
            "download_sentinel2.py for Process API requests. Default: 2400"
        ),
    )

    return parser.parse_args()


def search_candidates(
    catalog: SentinelHubCatalog,
    collection: DataCollection,
    bbox: BBox,
    start_date: str,
    end_date: str,
    cloud_limit: float,
) -> list[Candidate]:
    search = catalog.search(
        collection,
        bbox=bbox,
        time=(start_date, end_date),
        filter=f"eo:cloud_cover < {cloud_limit}",
        fields={
            "include": [
                "id",
                "properties.datetime",
                "properties.eo:cloud_cover",
            ],
            "exclude": [],
        },
    )

    candidates: list[Candidate] = []

    for items in group_catalogue_items(search):
        cloud_values = [
            item.get("properties", {}).get("eo:cloud_cover")
            for item in items
        ]
        cloud_values = [
            float(value)
            for value in cloud_values
            if value is not None
        ]

        datetimes = sorted(
            normalise_datetime(item["properties"]["datetime"])
            for item in items
        )

        candidates.append(
            Candidate(
                datetime=datetimes[0],
                datetimes=datetimes,
                catalogue_cloud_percent=(
                    min(cloud_values) if cloud_values else None
                ),
                local_cloud_percent=None,
                valid_pixel_percent=None,
                item_ids=[
                    str(item.get("id"))
                    for item in items
                    if item.get("id")
                ],
            )
        )

    # Initially rank using the product-level cloud metadata.
    candidates.sort(
        key=lambda candidate: (
            candidate.catalogue_cloud_percent
            if candidate.catalogue_cloud_percent is not None
            else float("inf"),
            candidate.datetime,
        )
    )

    return candidates


def assess_candidate(
    *,
    candidate: Candidate,
    bbox: BBox,
    config: SHConfig,
    collection: DataCollection,
    preview_resolution: float,
    preview_directory: Path,
) -> None:
    width, height = dimensions_for_bbox(
        bbox,
        preview_resolution,
    )

    # Keep preview dimensions modest for very elongated or large AOIs.
    scale = max(width / 1600, height / 1600, 1.0)
    width = max(1, round(width / scale))
    height = max(1, round(height / scale))

    interval = group_time_interval(candidate.datetimes)

    quality = request_data(
        config=config,
        collection=collection,
        bbox=bbox,
        size=(width, height),
        time_interval=interval,
        evalscript=SCL_EVALSCRIPT,
    )

    local_cloud, valid_percent = calculate_local_cloud(quality)

    candidate.local_cloud_percent = local_cloud
    candidate.valid_pixel_percent = valid_percent

    preview = request_data(
        config=config,
        collection=collection,
        bbox=bbox,
        size=(width, height),
        time_interval=interval,
        evalscript=PREVIEW_EVALSCRIPT,
    )

    if preview.dtype != np.uint8:
        preview = np.clip(preview, 0, 255).astype(np.uint8)

    timestamp = candidate.datetime.strftime("%Y%m%dT%H%M%SZ")
    preview_path = preview_directory / f"{timestamp}.jpg"

    Image.fromarray(preview[:, :, :3], mode="RGB").save(
        preview_path,
        quality=92,
    )

    candidate.preview_path = str(preview_path)


def main() -> int:
    args = parse_arguments()

    start = parse_date(args.start)
    end = parse_date(args.end)

    if end < start:
        raise ValueError("--end must be on or after --start.")

    south, west, north, east = args.bbox

    if west >= east or south >= north:
        raise ValueError(
            "Invalid bounding box. Expected west < east and south < north."
        )

    if not -180 <= west <= 180 or not -180 <= east <= 180:
        raise ValueError("Longitude values must be between -180 and 180.")

    if not -90 <= south <= 90 or not -90 <= north <= 90:
        raise ValueError("Latitude values must be between -90 and 90.")

    if args.resolution <= 0:
        raise ValueError("--resolution must be greater than zero.")

    if not 1 <= args.tile_size <= 2500:
        raise ValueError("--tile-size must be between 1 and 2500.")

    output_directory = Path(args.output)
    preview_directory = output_directory / "previews"

    output_directory.mkdir(parents=True, exist_ok=True)
    preview_directory.mkdir(parents=True, exist_ok=True)

    config = load_config()
    collection = make_collection(config)

    wgs84_bbox = BBox(
        [west, south, east, north],
        crs=CRS.WGS84,
    )

    catalog = SentinelHubCatalog(config=config)

    print(
        f"Searching {args.start} to {args.end} for Sentinel-2 L2A data..."
    )

    candidates = search_candidates(
        catalog=catalog,
        collection=collection,
        bbox=wgs84_bbox,
        start_date=args.start,
        end_date=args.end,
        cloud_limit=args.catalogue_cloud_limit,
    )

    if not candidates:
        print(
            "No acquisitions met the catalogue cloud-cover filter.",
            file=sys.stderr,
        )
        return 1

    candidates = candidates[: args.max_candidates]

    print(
        f"Assessing local cloud cover for {len(candidates)} "
        "candidate acquisition(s)..."
    )

    assessed_candidates: list[Candidate] = []

    for number, candidate in enumerate(candidates, start=1):
        timestamp = candidate.datetime.strftime("%Y-%m-%d %H:%M:%S")

        print(
            f"[{number}/{len(candidates)}] Assessing {timestamp} UTC..."
        )

        try:
            assess_candidate(
                candidate=candidate,
                bbox=wgs84_bbox,
                config=config,
                collection=collection,
                preview_resolution=args.preview_resolution,
                preview_directory=preview_directory,
            )
        except Exception as error:
            print(
                f"  Skipping acquisition because assessment failed: {error}",
                file=sys.stderr,
            )
            continue

        assessed_candidates.append(candidate)

    if not assessed_candidates:
        print(
            "None of the candidate acquisitions could be assessed.",
            file=sys.stderr,
        )
        return 1

    # Final ranking uses cloud cover calculated within the AOI.
    assessed_candidates.sort(
        key=lambda candidate: (
            candidate.local_cloud_percent
            if candidate.local_cloud_percent is not None
            else float("inf"),
            -(
                candidate.valid_pixel_percent
                if candidate.valid_pixel_percent is not None
                else 0
            ),
            candidate.datetime,
        )
    )

    print_candidates(assessed_candidates)

    candidates_csv = output_directory / "candidates.csv"
    save_candidates_csv(assessed_candidates, candidates_csv)

    parameters_path = output_directory / "search_parameters.json"
    save_search_parameters(
        path=parameters_path,
        wgs84_bounds=(west, south, east, north),
        start_date=args.start,
        end_date=args.end,
        resolution=args.resolution,
        tile_size=args.tile_size,
    )

    print(f"\nCandidate table saved to: {candidates_csv}")
    print(f"Search parameters saved to: {parameters_path}")
    print(
        "\nRun download_sentinel2.py "
        f"--output {args.output} to select and download an acquisition."
    )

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
