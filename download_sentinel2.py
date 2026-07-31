#!/usr/bin/env python3

"""
Search for and download one Sentinel-2 Level 2A acquisition from the
Copernicus Data Space Ecosystem.

Outputs:
    candidates.csv
    previews/*.jpg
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
import csv
import json
import math
import os
import sys

# Ignore PROJ paths inherited from unrelated installations such as PostGIS.
os.environ.pop("PROJ_DATA", None)
os.environ.pop("PROJ_LIB", None)

import rasterio
from rasterio._env import PROJDataFinder

rasterio_proj_data = PROJDataFinder().search()

if not rasterio_proj_data:
    raise RuntimeError(
        "Rasterio's bundled PROJ data directory could not be found."
    )

os.environ["PROJ_DATA"] = rasterio_proj_data

from rasterio.crs import CRS as RasterioCRS
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import rasterio
from dotenv import load_dotenv
from PIL import Image
from sentinelhub import (
    BBox,
    CRS,
    DataCollection,
    MimeType,
    MosaickingOrder,
    SentinelHubCatalog,
    SentinelHubRequest,
    SHConfig,
    bbox_to_dimensions,
)


CDSE_BASE_URL = "https://sh.dataspace.copernicus.eu"
CDSE_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)

SPECTRAL_BANDS = [
    ("B02", "Blue"),
    ("B03", "Green"),
    ("B04", "Red"),
    ("B05", "Red edge 1"),
    ("B06", "Red edge 2"),
    ("B07", "Red edge 3"),
    ("B08", "Near infrared"),
    ("B11", "Short-wave infrared 1"),
    ("B12", "Short-wave infrared 2"),
]

# Sentinel-2 L2A Scene Classification Layer values.
SCL_CLASSES = {
    0: "No data",
    1: "Saturated or defective",
    2: "Topographic cast shadow",
    3: "Cloud shadow",
    4: "Vegetation",
    5: "Bare soil / exposed ground",
    6: "Water",
    7: "Unclassified",
    8: "Cloud, medium probability",
    9: "Cloud, high probability",
    10: "Thin cirrus",
    11: "Snow or ice",
}

CLOUD_SCL_VALUES = {3, 8, 9, 10}
CLOUD_AND_SNOW_SCL_VALUES = {3, 8, 9, 10, 11}


@dataclass
class Candidate:
    datetime: datetime
    catalogue_cloud_percent: float | None
    local_cloud_percent: float | None
    valid_pixel_percent: float | None
    item_ids: list[str]
    preview_path: str | None = None


@dataclass
class Tile:
    row_offset: int
    column_offset: int
    width: int
    height: int
    bbox: BBox


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find and download one Sentinel-2 L2A acquisition for a bounding box."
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
        help="Output pixel size in metres. Default: 10",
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
            "Maximum tile width and height in pixels for Process API requests. "
            "Default: 2400"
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
        help="Overwrite existing output GeoTIFFs.",
    )

    return parser.parse_args()


def parse_date(value: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(
            tzinfo=timezone.utc
        )
    except ValueError as error:
        raise ValueError(
            f"Invalid date {value!r}; expected YYYY-MM-DD."
        ) from error


def load_config() -> SHConfig:
    load_dotenv()

    client_id = os.getenv("CLIENT_ID")
    client_secret = os.getenv("CLIENT_SECRET")

    if not client_id or not client_secret:
        raise RuntimeError(
            "CLIENT_ID and CLIENT_SECRET must be present in the .env file."
        )

    config = SHConfig()
    config.sh_client_id = client_id
    config.sh_client_secret = client_secret
    config.sh_base_url = CDSE_BASE_URL
    config.sh_token_url = CDSE_TOKEN_URL

    return config


def make_collection(config: SHConfig) -> DataCollection:
    """
    Define Sentinel-2 L2A using the Copernicus Data Space service URL.
    """
    return DataCollection.SENTINEL2_L2A.define_from(
        "sentinel-2-l2a-cdse",
        service_url=config.sh_base_url,
    )


def normalise_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed.astimezone(timezone.utc)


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

    grouped: dict[datetime, list[dict[str, Any]]] = defaultdict(list)

    for item in search:
        properties = item.get("properties", {})
        datetime_value = properties.get("datetime")

        if not datetime_value:
            continue

        acquisition_time = normalise_datetime(datetime_value)
        grouped[acquisition_time].append(item)

    candidates: list[Candidate] = []

    for acquisition_time, items in grouped.items():
        cloud_values = [
            item.get("properties", {}).get("eo:cloud_cover")
            for item in items
        ]
        cloud_values = [
            float(value)
            for value in cloud_values
            if value is not None
        ]

        candidates.append(
            Candidate(
                datetime=acquisition_time,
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


def exact_time_interval(
    acquisition_time: datetime,
) -> tuple[str, str]:
    """
    Use a narrow interval around one exact acquisition timestamp.
    """
    start = acquisition_time - timedelta(seconds=1)
    end = acquisition_time + timedelta(seconds=1)

    return (
        start.isoformat().replace("+00:00", "Z"),
        end.isoformat().replace("+00:00", "Z"),
    )


def dimensions_for_bbox(
    bbox: BBox,
    resolution: float,
) -> tuple[int, int]:
    """
    Calculate raster dimensions for a bounding box using a resolution
    expressed in metres.

    This works correctly even when the bounding box is in WGS84 degrees.
    """
    width, height = bbox_to_dimensions(
        bbox,
        resolution=resolution,
    )

    return max(1, width), max(1, height)


def request_data(
    *,
    config: SHConfig,
    collection: DataCollection,
    bbox: BBox,
    size: tuple[int, int],
    time_interval: tuple[str, str],
    evalscript: str,
    response_id: str = "default",
) -> np.ndarray:
    request = SentinelHubRequest(
        evalscript=evalscript,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=collection,
                time_interval=time_interval,
                mosaicking_order=MosaickingOrder.LEAST_CC,
            )
        ],
        responses=[
            SentinelHubRequest.output_response(
                response_id,
                MimeType.TIFF,
            )
        ],
        bbox=bbox,
        size=size,
        config=config,
    )

    results = request.get_data()

    if not results:
        raise RuntimeError("The Process API returned no raster data.")

    return np.asarray(results[0])


SCL_EVALSCRIPT = """
//VERSION=3

function setup() {
    return {
        input: [{
            bands: ["SCL", "dataMask"]
        }],
        output: {
            bands: 2,
            sampleType: "UINT8"
        }
    };
}

function evaluatePixel(sample) {
    return [
        sample.SCL,
        sample.dataMask
    ];
}
"""


PREVIEW_EVALSCRIPT = """
//VERSION=3

function setup() {
    return {
        input: [{
            bands: ["B02", "B03", "B04", "dataMask"],
            units: "REFLECTANCE"
        }],
        output: {
            bands: 3,
            sampleType: "UINT8"
        }
    };
}

function clamp(value, minimum, maximum) {
    return Math.max(minimum, Math.min(maximum, value));
}

function evaluatePixel(sample) {
    if (sample.dataMask === 0) {
        return [0, 0, 0];
    }

    // Simple brightened true-colour rendering for visual inspection.
    const gain = 3.0 * 255.0;

    return [
        clamp(sample.B04 * gain, 0, 255),
        clamp(sample.B03 * gain, 0, 255),
        clamp(sample.B02 * gain, 0, 255)
    ];
}
"""


SPECTRAL_EVALSCRIPT = """
//VERSION=3

function setup() {
    return {
        input: [{
            bands: [
                "B02", "B03", "B04",
                "B05", "B06", "B07",
                "B08", "B11", "B12"
            ],
            units: "REFLECTANCE"
        }],
        output: {
            bands: 9,
            sampleType: "FLOAT32"
        }
    };
}

function evaluatePixel(sample) {
    return [
        sample.B02,
        sample.B03,
        sample.B04,
        sample.B05,
        sample.B06,
        sample.B07,
        sample.B08,
        sample.B11,
        sample.B12
    ];
}
"""


QUALITY_EVALSCRIPT = """
//VERSION=3

function setup() {
    return {
        input: [{
            bands: ["SCL", "dataMask"]
        }],
        output: {
            bands: 2,
            sampleType: "UINT8"
        }
    };
}

function evaluatePixel(sample) {
    return [
        sample.SCL,
        sample.dataMask
    ];
}
"""


def calculate_local_cloud(
    quality_array: np.ndarray,
) -> tuple[float, float]:
    if quality_array.ndim != 3 or quality_array.shape[2] < 2:
        raise ValueError(
            f"Unexpected SCL result shape: {quality_array.shape}"
        )

    scl = quality_array[:, :, 0].astype(np.uint8)
    data_mask = quality_array[:, :, 1].astype(bool)

    total_pixels = data_mask.size
    valid_pixels = int(np.count_nonzero(data_mask))

    if total_pixels == 0:
        return 100.0, 0.0

    valid_percent = 100.0 * valid_pixels / total_pixels

    if valid_pixels == 0:
        return 100.0, valid_percent

    cloud_pixels = int(
        np.count_nonzero(
            data_mask & np.isin(scl, list(CLOUD_AND_SNOW_SCL_VALUES))
        )
    )

    local_cloud_percent = 100.0 * cloud_pixels / valid_pixels

    return local_cloud_percent, valid_percent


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

    interval = exact_time_interval(candidate.datetime)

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


def print_candidates(candidates: list[Candidate]) -> None:
    print()
    print("Ranked candidate acquisitions")
    print("-" * 95)
    print(
        f"{'No.':>3}  {'Acquisition UTC':<21} "
        f"{'AOI cloud':>10}  {'Catalogue':>10}  "
        f"{'Valid':>8}  Preview"
    )
    print("-" * 95)

    for index, candidate in enumerate(candidates, start=1):
        local = (
            f"{candidate.local_cloud_percent:.2f}%"
            if candidate.local_cloud_percent is not None
            else "n/a"
        )
        catalogue = (
            f"{candidate.catalogue_cloud_percent:.2f}%"
            if candidate.catalogue_cloud_percent is not None
            else "n/a"
        )
        valid = (
            f"{candidate.valid_pixel_percent:.2f}%"
            if candidate.valid_pixel_percent is not None
            else "n/a"
        )

        print(
            f"{index:>3}  "
            f"{candidate.datetime.strftime('%Y-%m-%d %H:%M:%S'):<21} "
            f"{local:>10}  "
            f"{catalogue:>10}  "
            f"{valid:>8}  "
            f"{candidate.preview_path or ''}"
        )


def save_candidates_csv(
    candidates: list[Candidate],
    path: Path,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "rank",
                "datetime_utc",
                "local_cloud_percent",
                "catalogue_cloud_percent",
                "valid_pixel_percent",
                "catalogue_item_ids",
                "preview",
            ]
        )

        for rank, candidate in enumerate(candidates, start=1):
            writer.writerow(
                [
                    rank,
                    candidate.datetime.isoformat(),
                    candidate.local_cloud_percent,
                    candidate.catalogue_cloud_percent,
                    candidate.valid_pixel_percent,
                    ";".join(candidate.item_ids),
                    candidate.preview_path,
                ]
            )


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


def utm_epsg_for_bbox(
    west: float,
    south: float,
    east: float,
    north: float,
) -> int:
    centre_lon = (west + east) / 2
    centre_lat = (south + north) / 2

    zone = int(math.floor((centre_lon + 180) / 6)) + 1
    zone = min(max(zone, 1), 60)

    return (32600 if centre_lat >= 0 else 32700) + zone


def projected_bounds(
    wgs84_bounds: tuple[float, float, float, float],
    target_epsg: int,
) -> tuple[float, float, float, float]:
    return transform_bounds(
        RasterioCRS.from_epsg(4326),
        RasterioCRS.from_epsg(target_epsg),
        *wgs84_bounds,
        densify_pts=21,
    )


def generate_tiles(
    *,
    west: float,
    south: float,
    east: float,
    north: float,
    width: int,
    height: int,
    resolution: float,
    tile_size: int,
    sentinel_crs: CRS,
) -> Iterator[Tile]:
    for row_offset in range(0, height, tile_size):
        tile_height = min(tile_size, height - row_offset)

        tile_north = north - row_offset * resolution
        tile_south = tile_north - tile_height * resolution

        for column_offset in range(0, width, tile_size):
            tile_width = min(tile_size, width - column_offset)

            tile_west = west + column_offset * resolution
            tile_east = tile_west + tile_width * resolution

            yield Tile(
                row_offset=row_offset,
                column_offset=column_offset,
                width=tile_width,
                height=tile_height,
                bbox=BBox(
                    [
                        tile_west,
                        tile_south,
                        tile_east,
                        tile_north,
                    ],
                    crs=sentinel_crs,
                ),
            )


def create_output_datasets(
    *,
    spectral_path: Path,
    quality_path: Path,
    crs_epsg: int,
    west: float,
    north: float,
    width: int,
    height: int,
    resolution: float,
) -> tuple[rasterio.io.DatasetWriter, rasterio.io.DatasetWriter]:
    transform = from_origin(
        west,
        north,
        resolution,
        resolution,
    )

    shared_profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "crs": RasterioCRS.from_epsg(crs_epsg),
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "bigtiff": "IF_SAFER",
    }

    spectral = rasterio.open(
        spectral_path,
        "w",
        count=len(SPECTRAL_BANDS),
        dtype="float32",
        predictor=3,
        nodata=None,
        **shared_profile,
    )

    quality = rasterio.open(
        quality_path,
        "w",
        count=2,
        dtype="uint8",
        predictor=2,
        nodata=None,
        **shared_profile,
    )

    for band_number, (band_code, description) in enumerate(
        SPECTRAL_BANDS,
        start=1,
    ):
        spectral.set_band_description(
            band_number,
            f"{band_code} - {description}",
        )

    quality.set_band_description(1, "SCL - Scene Classification Layer")
    quality.set_band_description(2, "dataMask")

    spectral.update_tags(
        product="Sentinel-2 Level 2A",
        units="Bottom-of-atmosphere surface reflectance",
    )

    quality.update_tags(
        product="Sentinel-2 Level 2A",
        SCL_classes=json.dumps(SCL_CLASSES),
    )

    return spectral, quality


def download_acquisition(
    *,
    candidate: Candidate,
    wgs84_bounds: tuple[float, float, float, float],
    output_directory: Path,
    config: SHConfig,
    collection: DataCollection,
    resolution: float,
    tile_size: int,
    overwrite: bool,
) -> dict[str, Any]:
    spectral_path = output_directory / "sentinel2_spectral.tif"
    quality_path = output_directory / "sentinel2_quality.tif"

    existing = [
        path
        for path in (spectral_path, quality_path)
        if path.exists()
    ]

    if existing and not overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Output file(s) already exist: {names}. "
            "Use --overwrite to replace them."
        )

    for path in existing:
        path.unlink()

    west_wgs84, south_wgs84, east_wgs84, north_wgs84 = (
        wgs84_bounds
    )

    target_epsg = utm_epsg_for_bbox(
        west_wgs84,
        south_wgs84,
        east_wgs84,
        north_wgs84,
    )

    west, south, east, north = projected_bounds(
        wgs84_bounds,
        target_epsg,
    )

    width = math.ceil((east - west) / resolution)
    height = math.ceil((north - south) / resolution)

    # Snap the eastern and southern edges to the pixel grid.
    east = west + width * resolution
    south = north - height * resolution

    sentinel_crs = CRS(f"EPSG:{target_epsg}")

    tiles = list(
        generate_tiles(
            west=west,
            south=south,
            east=east,
            north=north,
            width=width,
            height=height,
            resolution=resolution,
            tile_size=tile_size,
            sentinel_crs=sentinel_crs,
        )
    )

    interval = exact_time_interval(candidate.datetime)

    print()
    print(f"Output CRS: EPSG:{target_epsg}")
    print(f"Raster dimensions: {width:,} × {height:,} pixels")
    print(f"Resolution: {resolution:g} m")
    print(f"Number of API tiles: {len(tiles)}")
    print(f"Spectral output: {spectral_path}")
    print(f"Quality output: {quality_path}")
    print()

    spectral_dataset = None
    quality_dataset = None

    try:
        spectral_dataset, quality_dataset = create_output_datasets(
            spectral_path=spectral_path,
            quality_path=quality_path,
            crs_epsg=target_epsg,
            west=west,
            north=north,
            width=width,
            height=height,
            resolution=resolution,
        )

        for tile_number, tile in enumerate(tiles, start=1):
            print(
                f"Downloading tile {tile_number}/{len(tiles)} "
                f"({tile.width} × {tile.height})..."
            )

            spectral_array = request_data(
                config=config,
                collection=collection,
                bbox=tile.bbox,
                size=(tile.width, tile.height),
                time_interval=interval,
                evalscript=SPECTRAL_EVALSCRIPT,
            )

            quality_array = request_data(
                config=config,
                collection=collection,
                bbox=tile.bbox,
                size=(tile.width, tile.height),
                time_interval=interval,
                evalscript=QUALITY_EVALSCRIPT,
            )

            expected_spectral_shape = (
                tile.height,
                tile.width,
                len(SPECTRAL_BANDS),
            )
            expected_quality_shape = (
                tile.height,
                tile.width,
                2,
            )

            if spectral_array.shape != expected_spectral_shape:
                raise RuntimeError(
                    "Unexpected spectral tile shape. "
                    f"Expected {expected_spectral_shape}, "
                    f"received {spectral_array.shape}."
                )

            if quality_array.shape != expected_quality_shape:
                raise RuntimeError(
                    "Unexpected quality tile shape. "
                    f"Expected {expected_quality_shape}, "
                    f"received {quality_array.shape}."
                )

            window = Window(
                col_off=tile.column_offset,
                row_off=tile.row_offset,
                width=tile.width,
                height=tile.height,
            )

            spectral_dataset.write(
                np.moveaxis(
                    spectral_array.astype(np.float32, copy=False),
                    -1,
                    0,
                ),
                window=window,
            )

            quality_dataset.write(
                np.moveaxis(
                    quality_array.astype(np.uint8, copy=False),
                    -1,
                    0,
                ),
                window=window,
            )

    except Exception:
        # Remove incomplete products when a tile fails.
        if spectral_dataset is not None:
            spectral_dataset.close()

        if quality_dataset is not None:
            quality_dataset.close()

        spectral_path.unlink(missing_ok=True)
        quality_path.unlink(missing_ok=True)
        raise

    else:
        spectral_dataset.close()
        quality_dataset.close()

    return {
        "spectral_file": str(spectral_path),
        "quality_file": str(quality_path),
        "crs": f"EPSG:{target_epsg}",
        "resolution_metres": resolution,
        "width_pixels": width,
        "height_pixels": height,
        "projected_bounds": {
            "west": west,
            "south": south,
            "east": east,
            "north": north,
        },
        "api_tile_count": len(tiles),
    }


def save_metadata(
    *,
    path: Path,
    candidate: Candidate,
    wgs84_bounds: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    download_metadata: dict[str, Any],
) -> None:
    west, south, east, north = wgs84_bounds

    metadata = {
        "source": "Copernicus Data Space Ecosystem Sentinel Hub APIs",
        "collection": "Sentinel-2 Level 2A",
        "processing_level": "L2A",
        "reflectance": "Bottom-of-atmosphere surface reflectance",
        "selected_acquisition_utc": candidate.datetime.isoformat(),
        "search_period": {
            "start": start_date,
            "end": end_date,
        },
        "area_of_interest_wgs84": {
            "west": west,
            "south": south,
            "east": east,
            "north": north,
        },
        "cloud_statistics": {
            "local_aoi_cloud_percent": candidate.local_cloud_percent,
            "catalogue_cloud_percent": (
                candidate.catalogue_cloud_percent
            ),
            "valid_pixel_percent": candidate.valid_pixel_percent,
            "cloud_scl_classes": sorted(CLOUD_SCL_VALUES),
            "cloud_and_snow_scl_classes": sorted(
                CLOUD_AND_SNOW_SCL_VALUES
            ),
        },
        "catalogue_item_ids": candidate.item_ids,
        "spectral_bands": [
            {
                "output_band": index,
                "sentinel_band": code,
                "description": description,
            }
            for index, (code, description) in enumerate(
                SPECTRAL_BANDS,
                start=1,
            )
        ],
        "quality_bands": [
            {
                "output_band": 1,
                "name": "SCL",
                "classes": SCL_CLASSES,
            },
            {
                "output_band": 2,
                "name": "dataMask",
            },
        ],
        "download": download_metadata,
    }

    path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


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

    print(f"\nCandidate table saved to: {candidates_csv}")

    selected = choose_candidate(
        assessed_candidates,
        args.select,
    )

    print()
    print(
        "Selected acquisition: "
        f"{selected.datetime.strftime('%Y-%m-%d %H:%M:%S')} UTC"
    )
    print(
        "Estimated cloud/snow over AOI: "
        f"{selected.local_cloud_percent:.2f}%"
    )

    download_metadata = download_acquisition(
        candidate=selected,
        wgs84_bounds=(west, south, east, north),
        output_directory=output_directory,
        config=config,
        collection=collection,
        resolution=args.resolution,
        tile_size=args.tile_size,
        overwrite=args.overwrite,
    )

    metadata_path = output_directory / "metadata.json"

    save_metadata(
        path=metadata_path,
        candidate=selected,
        wgs84_bounds=(west, south, east, north),
        start_date=args.start,
        end_date=args.end,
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