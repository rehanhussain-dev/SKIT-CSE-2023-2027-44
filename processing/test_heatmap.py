import io
import unittest

import matplotlib.image as mpimg
from shapely.geometry import box, shape

from heatmap import ZONE_COLOURS, make_heatmap
from make_synthetic_grid import DEFAULT_POLYGON, NODATA, UTM_CRS, build_grid
from mask_field import mask_field


def read_png(png_bytes):
    """Decode PNG bytes into a float RGBA array."""
    return mpimg.imread(io.BytesIO(png_bytes), format="png")


def pixels_inside(polygon):
    """How many grid pixels the masking step counts as inside the field."""
    values, transform = build_grid(polygon)
    _, inside = mask_field(values, transform, UTM_CRS, polygon, NODATA)
    return int(inside.sum())


class HeatmapTests(unittest.TestCase):
    def setUp(self):
        self.polygon = shape(DEFAULT_POLYGON)
        self.png, self.bounds = make_heatmap(self.polygon)
        self.picture = read_png(self.png)

    def test_coloured_pixels_equal_field_pixels(self):
        coloured = int((self.picture[:, :, 3] > 0).sum())
        self.assertEqual(coloured, pixels_inside(self.polygon))

    def test_three_zones_are_roughly_equal_thirds(self):
        visible = self.picture[:, :, 3] > 0
        coloured = int(visible.sum())
        # The red channel is enough to tell the three zone colours apart
        for label, rgb in ZONE_COLOURS.items():
            red = rgb[0] / 255
            count = int((visible & (abs(self.picture[:, :, 0] - red) < 0.01)).sum())
            self.assertGreater(count / coloured, 0.30, label)
            self.assertLess(count / coloured, 0.37, label)

    def test_bounds_are_south_west_north_east_and_hold_the_polygon(self):
        (south, west), (north, east) = self.bounds
        self.assertLess(south, north)
        self.assertLess(west, east)
        min_x, min_y, max_x, max_y = self.polygon.bounds
        self.assertLessEqual(west, min_x)
        self.assertLessEqual(south, min_y)
        self.assertGreaterEqual(east, max_x)
        self.assertGreaterEqual(north, max_y)

    def test_tiny_polygon_does_not_crash(self):
        # About 20 cm wide: zero or very few pixel centres inside
        tiny = box(75.844, 28.126, 75.844002, 28.126002)
        png, _ = make_heatmap(tiny)
        coloured = int((read_png(png)[:, :, 3] > 0).sum())
        count = pixels_inside(tiny)
        # Fewer than three pixels means no zones, so the image stays transparent
        self.assertEqual(coloured, 0 if count < 3 else count)


if __name__ == "__main__":
    unittest.main()