"""Build the result payload for one plot, without touching the database.

Usage:
    python processing/result_payload.py
"""

import json

from shapely.geometry import shape

from heatmap import legend_colours, make_heatmap
from make_synthetic_grid import DEFAULT_POLYGON
from model_output import raster_is_mock, raster_unit
from pipeline import process_field, process_polygon

# Fields that need the real model; they stay None until it exists
MODEL_FIELDS = (
    "season",
    "observation_date",
    "confidence_interval",
    "shap_drivers",
)


def advisory_keys(stress):
    """Text keys for the advice cards. The words live in the frontend."""
    if stress["heat_percent"] >= stress["salinity_percent"]:
        return ["heat_main_cause", "salinity_secondary_cause"]
    return ["salinity_main_cause", "heat_secondary_cause"]


def build_result(plot_id, polygon_geojson, heatmap_url, raster_path=None):
    """Return the full result dictionary described in docs/payload-schema.md.

    With raster_path the yield comes from the model's raster file, otherwise
    from the synthetic test grid.
    """
    if raster_path is None:
        computed = process_polygon(polygon_geojson)
        yield_is_mock = True
    else:
        computed = process_field(
            polygon_geojson, raster_path, unit=raster_unit(raster_path)
        )
        # A sample file from the model team can still say it is only a test
        yield_is_mock = raster_is_mock(raster_path)

    _, bounds = make_heatmap(shape(polygon_geojson), raster_path)

    mock_parts = ["yield_grid"] if yield_is_mock else []
    mock_parts += ["stress_breakdown", *MODEL_FIELDS]

    payload = {
        "plot_id": plot_id,
        "is_mock": True,
        "mock_parts": mock_parts,
        "unit": computed["unit"],
        "area_hectares": computed["area_hectares"],
        "yield_tons": computed["yield_tons"],
        "mean_yield_tons_per_hectare": computed["mean_yield_tons_per_hectare"],
        "stress_breakdown": computed["stress_breakdown"],
        "zones": computed["zones"],
        "heatmap": {
            "image_url": heatmap_url,
            "bounds": bounds,
            "crs": "EPSG:4326",
            "legend": legend_colours(),
        },
        "advisory_keys": advisory_keys(computed["stress_breakdown"]),
    }
    # Real model values do not exist yet, so we send null, never invented numbers
    for field in MODEL_FIELDS:
        payload[field] = None
    return payload


if __name__ == "__main__":
    result = build_result(1, DEFAULT_POLYGON, "http://127.0.0.1:8000/heatmap/")
    print(json.dumps(result, indent=2))