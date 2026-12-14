"""Draw a transparent yield heatmap (PNG) for one field polygon.

Usage:
    python processing/heatmap.py
    python processing/heatmap.py --geojson my_polygon.json

Pixels inside the field are coloured by yield third (low, medium, high),
the same split that zone_summary() uses. Everything else is transparent.
"""

import argparse
import io
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")  # no window, only files
import matplotlib.image as mpimg
import numpy as np
from rasterio.transform import array_bounds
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


def legend_colours():
    """Hex colour for each zone label, for the legend in the UI."""
    return {
        label: "#{:02x}{:02x}{:02x}".format(*rgb)
        for label, rgb in ZONE_COLOURS.items()
    }


def make_heatmap(polygon_lonlat):
    """Return (png_bytes, bounds) for one polygon given in lon/lat.

    bounds is [[south, west], [north, east]], the format Leaflet expects.
    """
    values, transform = build_grid(polygon_lonlat)
    _, inside = mask_field(values, transform, UTM_CRS, polygon_lonlat, NODATA)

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

    # The grid is in metres (UTM); Leaflet wants lat/lon corners
    west, south, east, north = array_bounds(
        values.shape[0], values.shape[1], transform
    )
    corners = gpd.GeoSeries([box(west, south, east, north)], crs=UTM_CRS)
    w, s, e, n = corners.to_crs("EPSG:4326").total_bounds
    bounds = [[float(s), float(w)], [float(n), float(e)]]

    buffer = io.BytesIO()
    mpimg.imsave(buffer, rgba, format="png")
    return buffer.getvalue(), bounds


def main():
    parser = argparse.ArgumentParser(description="Make a yield heatmap PNG.")
    parser.add_argument("--geojson", help="GeoJSON file with the field polygon")
    parser.add_argument("--out", default="processing/figures/heatmap_demo.png")
    args = parser.parse_args()

    png_bytes, bounds = make_heatmap(load_polygon(args.geojson))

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