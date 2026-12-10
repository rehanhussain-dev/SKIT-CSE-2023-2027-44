import unittest

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, box

from aggregate import aggregate, zone_summary
from mask_field import mask_field

UTM = "EPSG:32643"
NODATA = -9999.0
PIXEL = 2.5
PIXEL_AREA = PIXEL * PIXEL
ORIGIN_X, ORIGIN_Y = 500000.0, 3100000.0
SIZE = 100  # 100 x 100 pixels = 250 m x 250 m, every pixel holds 1 kg


def make_grid():
    values = np.ones((SIZE, SIZE), dtype="float32")
    transform = from_origin(ORIGIN_X, ORIGIN_Y, PIXEL, PIXEL)
    return values, transform


def to_lonlat(geometry_utm):
    """The pipeline expects lon/lat, so convert our metre-based shapes."""
    return gpd.GeoSeries([geometry_utm], crs=UTM).to_crs("EPSG:4326").iloc[0]


def run(polygon_utm, values=None):
    grid_values, transform = make_grid()
    if values is None:
        values = grid_values
    _, inside = mask_field(
        values, transform, UTM, to_lonlat(polygon_utm), NODATA
    )
    return aggregate(values, inside, PIXEL_AREA)


def run_with_zones(polygon_utm, values, unit="kg_per_pixel"):
    """Same as run(), but also returns the zones for the same pixels."""
    _, transform = make_grid()
    _, inside = mask_field(
        values, transform, UTM, to_lonlat(polygon_utm), NODATA
    )
    totals = aggregate(values, inside, PIXEL_AREA, unit)
    zones = zone_summary(values, inside, PIXEL_AREA, unit)
    return totals, zones


def make_gradient_grid():
    """Yield rises from 1 kg to 3 kg per pixel from left to right."""
    row = np.linspace(1, 3, SIZE, dtype="float32")
    return np.tile(row, (SIZE, 1))


class EdgeCaseTests(unittest.TestCase):
    def test_one_hectare_uniform_square(self):
        # 100 m x 100 m, edges on pixel boundaries: 40 x 40 pixels
        result = run(box(500050, 3099800, 500150, 3099900))
        self.assertEqual(result["pixel_count"], 1600)
        self.assertEqual(result["area_hectares"], 1.0)
        self.assertEqual(result["yield_tons"], 1.6)

    def test_polygon_smaller_than_one_pixel(self):
        # 1 m x 1 m square that does not contain any pixel centre
        result = run(box(500050.1, 3099898.9, 500051.1, 3099899.9))
        self.assertEqual(result["pixel_count"], 0)
        self.assertEqual(result["yield_tons"], 0.0)
        self.assertEqual(result["mean_yield_tons_per_hectare"], 0.0)

    def test_polygon_crossing_raster_edge(self):
        # Left half sticks out of the raster: only 20 x 40 pixels remain
        result = run(box(499950, 3099800, 500050, 3099900))
        self.assertEqual(result["pixel_count"], 800)

    def test_nodata_pixels_are_not_counted(self):
        values, _ = make_grid()
        values[40, 20:60] = NODATA  # one full row of the square is empty
        result = run(box(500050, 3099800, 500150, 3099900), values)
        self.assertEqual(result["pixel_count"], 1560)

    def test_multipolygon(self):
        parts = MultiPolygon(
            [
                box(500050, 3099850, 500100, 3099900),
                box(500150, 3099850, 500200, 3099900),
            ]
        )
        result = run(parts)
        self.assertEqual(result["pixel_count"], 800)

    def test_zones_high_above_mean_above_low(self):
        totals, zones = run_with_zones(
            box(500050, 3099800, 500150, 3099900), make_gradient_grid()
        )
        by_label = {zone["label"]: zone for zone in zones}
        mean = totals["mean_yield_tons_per_hectare"]
        self.assertEqual([z["label"] for z in zones], ["high", "medium", "low"])
        self.assertGreater(by_label["high"]["yield_tons_per_hectare"], mean)
        self.assertLess(by_label["low"]["yield_tons_per_hectare"], mean)

    def test_zones_average_matches_field_mean(self):
        totals, zones = run_with_zones(
            box(500050, 3099800, 500150, 3099900), make_gradient_grid()
        )
        total_area = sum(z["area_hectares"] for z in zones)
        weighted = sum(
            z["yield_tons_per_hectare"] * z["area_hectares"] for z in zones
        ) / total_area
        self.assertAlmostEqual(total_area, totals["area_hectares"], delta=0.001)
        self.assertAlmostEqual(
            weighted, totals["mean_yield_tons_per_hectare"], delta=0.01
        )

    def test_zones_match_mean_for_kg_per_m2(self):
        totals, zones = run_with_zones(
            box(500050, 3099800, 500150, 3099900),
            make_gradient_grid(),
            unit="kg_per_m2",
        )
        weighted = sum(
            z["yield_tons_per_hectare"] * z["area_hectares"] for z in zones
        ) / totals["area_hectares"]
        self.assertAlmostEqual(
            weighted, totals["mean_yield_tons_per_hectare"], delta=0.05
        )

    def test_too_few_pixels_gives_no_zones(self):
        values, _ = make_grid()
        # No pixel centre inside
        _, zones = run_with_zones(
            box(500050.1, 3099898.9, 500051.1, 3099899.9), values
        )
        self.assertEqual(zones, [])
        # Exactly two pixel centres inside: still fewer than three
        totals, zones = run_with_zones(
            box(500050, 3099898, 500055, 3099899.5), values
        )
        self.assertEqual(totals["pixel_count"], 2)
        self.assertEqual(zones, [])


if __name__ == "__main__":
    unittest.main()