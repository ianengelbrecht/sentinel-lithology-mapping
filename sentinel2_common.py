#!/usr/bin/env python3

"""
Shared constants, data types, and helpers used by search_sentinel2.py and
download_sentinel2.py to search, preview, and download Sentinel-2 Level 2A
imagery from the Copernicus Data Space Ecosystem.
"""

from __future__ import annotations

import csv
import json
import math
import os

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

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from dotenv import load_dotenv
from sentinelhub import (
    BBox,
    CRS,
    DataCollection,
    MimeType,
    MosaickingOrder,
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

# Adjacent-tile scenes from the same overpass are captured seconds apart;
# cluster items within this tolerance so an AOI spanning a tile boundary can
# be mosaicked from one combined request instead of one partial scene.
GROUP_TIME_TOLERANCE = timedelta(minutes=3)


@dataclass
class Candidate:
    # Representative timestamp (the earliest) used for display and ranking.
    datetime: datetime
    # All member acquisition timestamps, for adjacent-tile groups spanning
    # more than one scene.
    datetimes: list[datetime]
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


def group_catalogue_items(
    items: Iterator[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """
    Chain-cluster catalogue items so consecutive items within
    GROUP_TIME_TOLERANCE of each other end up in the same acquisition group.
    """
    dated_items: list[tuple[datetime, dict[str, Any]]] = []

    for item in items:
        datetime_value = item.get("properties", {}).get("datetime")

        if not datetime_value:
            continue

        dated_items.append((normalise_datetime(datetime_value), item))

    dated_items.sort(key=lambda pair: pair[0])

    groups: list[list[tuple[datetime, dict[str, Any]]]] = []

    for acquisition_time, item in dated_items:
        if (
            groups
            and acquisition_time - groups[-1][-1][0] <= GROUP_TIME_TOLERANCE
        ):
            groups[-1].append((acquisition_time, item))
        else:
            groups.append([(acquisition_time, item)])

    return [[item for _, item in group] for group in groups]


def group_time_interval(
    datetimes: list[datetime],
) -> tuple[str, str]:
    """
    Build an interval spanning every scene in an acquisition group, so the
    Process API mosaics adjacent tiles into one combined result.
    """
    start = min(datetimes) - timedelta(seconds=1)
    end = max(datetimes) + timedelta(seconds=1)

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


def print_candidates(candidates: list[Candidate]) -> None:
    print()
    print("Ranked candidate acquisitions")
    print("-" * 104)
    print(
        f"{'No.':>3}  {'Acquisition UTC':<21} "
        f"{'AOI cloud':>10}  {'Catalogue':>10}  "
        f"{'Valid':>8}  {'Scenes':>6}  Preview"
    )
    print("-" * 104)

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
            f"{len(candidate.datetimes):>6}  "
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
                "scene_count",
                "scene_datetimes_utc",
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
                    len(candidate.datetimes),
                    ";".join(
                        item_datetime.isoformat()
                        for item_datetime in candidate.datetimes
                    ),
                    candidate.local_cloud_percent,
                    candidate.catalogue_cloud_percent,
                    candidate.valid_pixel_percent,
                    ";".join(candidate.item_ids),
                    candidate.preview_path,
                ]
            )


def _parse_optional_float(value: str) -> float | None:
    return float(value) if value not in (None, "") else None


def load_candidates_csv(path: Path) -> list[Candidate]:
    """
    Reconstruct the ranked candidates produced by search_sentinel2.py.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run search_sentinel2.py first."
        )

    candidates: list[Candidate] = []

    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            datetimes = [
                normalise_datetime(value)
                for value in row["scene_datetimes_utc"].split(";")
                if value
            ]

            candidates.append(
                Candidate(
                    datetime=normalise_datetime(row["datetime_utc"]),
                    datetimes=datetimes
                    or [normalise_datetime(row["datetime_utc"])],
                    catalogue_cloud_percent=_parse_optional_float(
                        row["catalogue_cloud_percent"]
                    ),
                    local_cloud_percent=_parse_optional_float(
                        row["local_cloud_percent"]
                    ),
                    valid_pixel_percent=_parse_optional_float(
                        row["valid_pixel_percent"]
                    ),
                    item_ids=[
                        item_id
                        for item_id in row["catalogue_item_ids"].split(";")
                        if item_id
                    ],
                    preview_path=row["preview"] or None,
                )
            )

    if not candidates:
        raise ValueError(f"{path} contains no candidate rows.")

    return candidates


def save_search_parameters(
    *,
    path: Path,
    wgs84_bounds: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    resolution: float,
    tile_size: int,
) -> None:
    west, south, east, north = wgs84_bounds

    path.write_text(
        json.dumps(
            {
                "area_of_interest_wgs84": {
                    "west": west,
                    "south": south,
                    "east": east,
                    "north": north,
                },
                "search_period": {
                    "start": start_date,
                    "end": end_date,
                },
                "resolution_metres": resolution,
                "tile_size": tile_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_search_parameters(path: Path) -> dict[str, Any]:
    """
    Load the AOI, search period, and download settings saved by
    search_sentinel2.py.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run search_sentinel2.py first."
        )

    return json.loads(path.read_text(encoding="utf-8"))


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

    interval = group_time_interval(candidate.datetimes)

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
        "combined_acquisitions_utc": [
            item_datetime.isoformat() for item_datetime in candidate.datetimes
        ],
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
