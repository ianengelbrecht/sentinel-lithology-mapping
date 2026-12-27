import argparse
import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box


def create_areas(root_dir: Path) -> None:
    records = []

    for subdir in sorted(root_dir.iterdir()):
        if not subdir.is_dir():
            continue

        metadata_path = subdir / "metadata.json"

        if not metadata_path.is_file():
            print(f"Skipping {subdir.name}: no metadata.json")
            continue

        with metadata_path.open(encoding="utf-8-sig") as f:
            metadata = json.load(f)

        aoi = metadata["area_of_interest_wgs84"]

        west = float(aoi["west"])
        south = float(aoi["south"])
        east = float(aoi["east"])
        north = float(aoi["north"])

        if not (-180 <= west < east <= 180 
                and -90 <= south < north <= 90):
            raise ValueError(f"Invalid bounds in {metadata_path}")

        records.append({
            "area": subdir.name,
            "geometry": box(west, south, east, north),
        })

    if not records:
        print("No areas found.")
        return

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")

    output_path = root_dir / "areas.shp"

    gdf.to_file(
        output_path,
        driver="ESRI Shapefile",
        index=False
    )

    print(f"Created {output_path} with {len(gdf)} polygons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root_dir",
        type=Path,
        nargs="?",
        default=Path.cwd()
    )
    args = parser.parse_args()
    create_areas(args.root_dir.resolve())