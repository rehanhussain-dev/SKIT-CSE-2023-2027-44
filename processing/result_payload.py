"""Build the result payload for one plot, without touching the database.

Usage:
    python processing/result_payload.py
"""

import json

from shapely.geometry import shape

from heatmap import legend_colours, make_heatmap
from make_synthetic_grid import DEFAULT_POLYGON
from pipeline import process_polygon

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


def build_result(plot_id, polygon_geojson, heatmap_url):
    """Return the full result dictionary described in docs/payload-schema.md."""
    computed = process_polygon(polygon_geojson)
    _, bounds = make_heatmap(shape(polygon_geojson))

    payload = {
        "plot_id": plot_id,
        "is_mock": True,
        "mock_parts": ["yield_grid", "stress_breakdown", *MODEL_FIELDS],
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