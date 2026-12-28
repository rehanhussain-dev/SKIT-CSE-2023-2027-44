"""Find the model's yield raster for one plot, and read what the file says about itself.

The folder comes from the MODEL_OUTPUT_DIR setting. A raster is looked up as
<MODEL_OUTPUT_DIR>/<plot_code>.tif. If the folder is not set, the file is missing,
or the raster does not fully cover the field, None is returned and the caller
falls back to the synthetic test grid.
"""

import os
import re
from pathlib import Path

import geopandas as gpd
import rasterio
from shapely.geometry import box

from aggregate import DEFAULT_UNIT, SUPPORTED_UNITS

# plot_code is typed by a farmer, so only plain file names are accepted.
# This blocks names such as ../secret or C:\secret
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def model_raster_for(plot_code, polygon_lonlat, directory=None):
    """Return the path of the model raster that fully covers the field, or None."""
    folder = os.getenv("MODEL_OUTPUT_DIR", "") if directory is None else directory
    if not folder or not SAFE_NAME.fullmatch(plot_code or ""):
        return None

    path = Path(folder) / f"{plot_code}.tif"
    if not path.is_file():
        return None

    with rasterio.open(path) as src:
        raster_box = box(*src.bounds)
        crs = src.crs

    polygon = gpd.GeoSeries([polygon_lonlat], crs="EPSG:4326").to_crs(crs).iloc[0]
    # A field that sticks out of the raster would be counted only in part,
    # which gives a yield that looks real but is too low
    return path if raster_box.contains(polygon) else None


def raster_unit(path):
    """Yield unit written in the file (tag YIELD_UNIT); kg per pixel when it says nothing."""
    with rasterio.open(path) as src:
        unit = src.tags().get("YIELD_UNIT", DEFAULT_UNIT)
    if unit not in SUPPORTED_UNITS:
        # A wrong unit would change the yield by 6.25 times, so stop instead of guessing
        raise ValueError(f"Unsupported YIELD_UNIT '{unit}' in {path}")
    return unit


def raster_is_mock(path):
    """True when the file says it is a test sample (tag IS_MOCK=true)."""
    with rasterio.open(path) as src:
        return src.tags().get("IS_MOCK", "").lower() == "true"