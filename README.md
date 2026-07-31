## Classifying rock types for an area using Sentinel imagery

Intended to help find scorpions. 

Workflow:
- Run `download_sentinel2.py` with a bounding box to select and download appropriate imagery.
- Run `classify_sentinel2.py` to get the PCA results. Pull these into QGIS to visualize.

For mapping similar areas to a predefined set of pixels (e.g. known species habitat):
- Create a point layer in QGIS and intersect with the PCA layer using Sample raster values tool.
- Export that as a CSV
- Run `similar_pixels.py`
- Display the results as needed in QGIS again.

TODO: clustering of the PCA result to get better habitat groupings