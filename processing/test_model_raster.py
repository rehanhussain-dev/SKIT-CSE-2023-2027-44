import io
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import matplotlib.image as mpimg
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

from heatmap import make_heatmap
from model_output import model_raster_for, raster_unit
from result_payload import build_result
from test_result_payload import contract_problems

UTM = "EPSG:32643"
PIXEL = 2.5
ORIGIN_X, ORIGIN_Y = 500000.0, 3000000.0
SIZE = 200  # 200 x 200 pixels = 500 m x 500 m
ROW = np.linspace(1, 3, SIZE, dtype="float32")  # yield rises left to right


def write_raster(path, tags):
    values = np.tile(ROW, (SIZE, 1))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=SIZE,
        width=SIZE,
        count=1,
        dtype="float32",
        crs=UTM,
        transform=from_origin(ORIGIN_X, ORIGIN_Y, PIXEL, PIXEL),
        nodata=-9999.0,
    ) as dst:
        dst.write(values, 1)
        dst.update_tags(**tags)


def lonlat(utm_box):
    return gpd.GeoSeries([utm_box], crs=UTM).to_crs("EPSG:4326").iloc[0]


# 100 m x 100 m field (40 x 40 pixels, columns 80 to 119), well inside the raster
FIELD = lonlat(box(500200, 2999700, 500300, 2999800))


class ModelRasterTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.path = Path(self.folder) / "FIELD_0001.tif"
        write_raster(self.path, {"YIELD_UNIT": "kg_per_pixel"})

    def test_result_comes_from_the_raster(self):
        result = build_result(
            1, mapping(FIELD), "http://testserver/heatmap/", raster_path=self.path
        )
        expected_tons = 40 * float(ROW[80:120].sum()) / 1000
        self.assertEqual(result["area_hectares"], 1.0)
        self.assertAlmostEqual(result["yield_tons"], expected_tons, delta=0.001)
        self.assertEqual(result["unit"], "kg_per_pixel")
        self.assertNotIn("yield_grid", result["mock_parts"])
        self.assertEqual(contract_problems(result), [])

    def test_sample_file_that_says_mock_stays_in_mock_parts(self):
        sample = Path(self.folder) / "SAMPLE.tif"
        write_raster(sample, {"YIELD_UNIT": "kg_per_pixel", "IS_MOCK": "true"})
        result = build_result(1, mapping(FIELD), "http://x/", raster_path=sample)
        self.assertIn("yield_grid", result["mock_parts"])
        self.assertEqual(contract_problems(result), [])

    def test_unknown_unit_is_refused(self):
        odd = Path(self.folder) / "ODD.tif"
        write_raster(odd, {"YIELD_UNIT": "tons_per_acre"})
        with self.assertRaises(ValueError):
            raster_unit(odd)

    def test_raster_is_found_only_when_it_covers_the_field(self):
        self.assertEqual(
            model_raster_for("FIELD_0001", FIELD, directory=self.folder), self.path
        )
        outside = lonlat(box(501000, 2999700, 501100, 2999800))
        sticking_out = lonlat(box(500450, 2999700, 500550, 2999800))
        self.assertIsNone(model_raster_for("FIELD_0001", outside, self.folder))
        self.assertIsNone(model_raster_for("FIELD_0001", sticking_out, self.folder))

    def test_missing_file_bad_names_and_no_folder_give_none(self):
        self.assertIsNone(model_raster_for("FIELD_9999", FIELD, self.folder))
        self.assertIsNone(model_raster_for("../FIELD_0001", FIELD, self.folder))
        self.assertIsNone(model_raster_for("", FIELD, self.folder))
        self.assertIsNone(model_raster_for("FIELD_0001", FIELD, directory=""))

    def test_heatmap_is_cropped_to_the_field(self):
        png, bounds = make_heatmap(FIELD, self.path)
        picture = mpimg.imread(io.BytesIO(png), format="png")
        # 40 field pixels plus 20 pixels of margin on each side
        self.assertEqual(picture.shape[:2], (80, 80))
        self.assertEqual(int((picture[:, :, 3] > 0).sum()), 1600)

        (south, west), (north, east) = bounds
        min_x, min_y, max_x, max_y = FIELD.bounds
        self.assertLessEqual(west, min_x)
        self.assertLessEqual(south, min_y)
        self.assertGreaterEqual(east, max_x)
        self.assertGreaterEqual(north, max_y)


if __name__ == "__main__":
    unittest.main()