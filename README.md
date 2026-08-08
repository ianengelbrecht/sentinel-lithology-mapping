## Classifying rock types for an area using Sentinel imagery

Intended to help find scorpions. 

Workflow:
- Run `search_sentinel2.py` with a bounding box (bottom left, top right - no commas) to search for imagery, generate previews, and rank candidates into `candidates.csv`.
- Run `download_sentinel2.py` to pick a candidate from that table and download its full-resolution imagery. Re-run this without re-running the search if the download fails or needs retrying.
- Run `classify_sentinel2.py` to get the PCA results. Pull these into QGIS to visualize.

For mapping similar areas to a predefined set of pixels (e.g. known species habitat):
- Create a point layer in QGIS and intersect with the PCA layer using Sample raster values tool.
- Export that as a CSV
- Run `similar_pixels.py`
- Display the results as needed in QGIS again.

TODO: clustering of the PCA result to get better habitat groupings

Remember to upload all the cool stuff you find to iNat!