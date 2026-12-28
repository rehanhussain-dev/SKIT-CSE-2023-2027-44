"""Draw a transparent yield heatmap (PNG) for one field polygon.

Usage:
    python processing/heatmap.py
    python processing/heatmap.py --geojson my_polygon.json
    python processing/heatmap.py --raster my_model_output.tif

Pixels inside the field are coloured by yield third (low, medium, high),
the same split that zone_summary() uses. Everything else is transparent.
Without --raster the synthetic test grid is used.
"""

import argparse
import io
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")  # no window, only files
import matplotlib.image as mpimg
import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from shapely.geometry import box

from make_synthetic_grid import NODATA, UTM_CRS, build_grid, load_polygon
from mask_field import mask_field

# Order matters: index 0 is the lowest third of the yield
ZONE_LABELS = ("low", "medium", "high")
ZONE_COLOURS = {
    "low": (217, 83, 79),
    "medium": (240, 173, 78),
    "high": (46, 125, 50),
}
ALPHA = 180  # 0 to 255, so the map underneath stays visible

# A model raster can cover much more than one field, so the picture keeps
# only the field plus this many pixels around it
CROP_MARGIN_PIXELS = 20


def legend_colours():
    """Hex colour for each zone label, for the legend in the UI."""
    return {
        label: "#{:02x}{:02x}{:02x}".format(*rgb)
        for label, rgb in ZONE_COLOURS.items()
    }


def load_grid(polygon_lonlat, raster_path=None):
    """Return (values, transform, crs, nodata) from a model raster or the test grid."""
    if raster_path is None:
        values, transform = build_grid(polygon_lonlat)
        return values, transform, UTM_CRS, NODATA

    with rasterio.open(raster_path) as src:
        values = src.read(1).astype("float32")
        nodata = src.nodata if src.nodata is not None else np.nan
        return values, src.transform, src.crs, nodata


def crop_to_field(values, inside, transform, margin=CROP_MARGIN_PIXELS):
    """Cut the arrays down to the field plus a small margin, and shift the transform."""
    rows, cols = np.where(inside)
    if rows.size == 0:
        return values, inside, transform

    top = max(int(rows.min()) - margin, 0)
    bottom = min(int(rows.max()) + margin + 1, values.shape[0])
    left = max(int(cols.min()) - margin, 0)
    right = min(int(cols.max()) + margin + 1, values.shape[1])

    window = Window(left, top, right - left, bottom - top)
    cropped_transform = window_transform(window, transform)
    return (
        values[top:bottom, left:right],
        inside[top:bottom, left:right],
        cropped_transform,
    )


def make_heatmap(polygon_lonlat, raster_path=None):
    """Return (png_bytes, bounds) for one polygon given in lon/lat.

    bounds is [[south, west], [north, east]], the format Leaflet expects.
    With raster_path the model's raster is used, otherwise the test grid.
    """
    values, transform, crs, nodata = load_grid(polygon_lonlat, raster_path)
    _, inside = mask_field(values, transform, crs, polygon_lonlat, nodata)

    if raster_path is not None:
        values, inside, transform = crop_to_field(values, inside, transform)

    # Start fully transparent, then paint the pixels inside the field
    rgba = np.zeros((*values.shape, 4), dtype="uint8")
    field_values = values[inside]

    # Same rule as zone_summary(): three zones need at least three pixels
    if field_values.size >= 3:
        cut_low, cut_high = np.quantile(field_values, [1 / 3, 2 / 3])
        zone_index = np.digitize(values, [cut_low, cut_high])
        for index, label in enumerate(ZONE_LABELS):
            pixels = inside & (zone_index == index)
            rgba[pixels] = (*ZONE_COLOURS[label], ALPHA)

    # The raster is in metres (UTM); Leaflet wants lat/lon corners
    west, south, east, north = array_bounds(
        values.shape[0], values.shape[1], transform
    )
    corners = gpd.GeoSeries([box(west, south, east, north)], crs=crs)
    w, s, e, n = corners.to_crs("EPSG:4326").total_bounds
    bounds = [[float(s), float(w)], [float(n), float(e)]]

    buffer = io.BytesIO()
    mpimg.imsave(buffer, rgba, format="png")
    return buffer.getvalue(), bounds


def main():
    parser = argparse.ArgumentParser(description="Make a yield heatmap PNG.")
    parser.add_argument("--geojson", help="GeoJSON file with the field polygon")
    parser.add_argument("--raster", help="Model yield GeoTIFF (default: test grid)")
    parser.add_argument("--out", default="processing/figures/heatmap_demo.png")
    args = parser.parse_args()

    png_bytes, bounds = make_heatmap(load_polygon(args.geojson), args.raster)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_bytes)

    picture = mpimg.imread(out_path)
    coloured = int((picture[:, :, 3] > 0).sum())

    print(f"Saved: {out_path} ({len(png_bytes)} bytes)")
    print(f"Image size: {picture.shape[1]} x {picture.shape[0]} pixels")
    print(f"Coloured pixels: {coloured}")
    print(f"Bounds: {bounds}")
    print(f"Legend: {legend_colours()}")


if __name__ == "__main__":
    main()