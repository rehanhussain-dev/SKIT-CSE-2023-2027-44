
"""
Yield unit conversion for future raster export.

Output convention:
    kg per pixel

Default pixel size:
    2.5 metres

This module performs unit conversion only.
It does not generate or validate crop yield predictions.
"""

import math

import numpy as np


PIXEL_SIZE_M = 2.5

NODATA_VALUE = -9999.0

YIELD_UNIT = 'kg_per_pixel'

OUTPUT_DTYPE = np.float32


def kg_ha_to_kg_per_pixel(
    yield_kg_ha,
    valid_mask,
    pixel_size_m=PIXEL_SIZE_M,
):
    """
    Convert a two-dimensional yield density grid
    from kg/ha to kg/pixel.

    Parameters
    ----------
    yield_kg_ha:
        Two-dimensional numerical array in kg/ha.

    valid_mask:
        Boolean array of the same shape.

        True identifies valid yield predictions.
        False identifies unavailable predictions.

    pixel_size_m:
        Square pixel size in metres.

    Returns
    -------
    numpy.ndarray:
        Float32 array containing kg/pixel.
        Invalid pixels contain -9999.

    The input mass basis is preserved.
    Dry biomass remains dry biomass after conversion.
    """

    pixel_size_m = float(pixel_size_m)

    if (
        not math.isfinite(pixel_size_m)
        or pixel_size_m <= 0
    ):

        raise ValueError(
            'Pixel size must be finite and positive.'
        )

    values = np.asarray(yield_kg_ha)

    mask = np.asarray(valid_mask)

    if (
        values.ndim != 2
        or values.size == 0
    ):

        raise ValueError(
            'Expected a nonempty 2D yield grid.'
        )

    if values.dtype.kind not in 'iuf':

        raise TypeError(
            'Yield values must be real numbers.'
        )

    if mask.shape != values.shape:

        raise ValueError(
            'Yield grid and mask shape mismatch.'
        )

    if mask.dtype != np.bool_:

        raise TypeError(
            'Valid mask must have boolean dtype.'
        )

    if not mask.any():

        raise ValueError(
            'No valid yield pixels available.'
        )

    valid_values = values[mask].astype(
        np.float64
    )

    if not np.isfinite(valid_values).all():

        raise ValueError(
            'Non-finite valid yield values.'
        )

    if np.any(valid_values < 0):

        raise ValueError(
            'Negative valid yield predictions.'
        )

    # Area of one square pixel in square metres.
    pixel_area_m2 = pixel_size_m ** 2

    # One hectare equals 10,000 square metres.
    converted = (
        valid_values
        * pixel_area_m2
        / 10000.0
    )

    if not np.isfinite(converted).all():

        raise ValueError(
            'Non-finite converted yield values.'
        )

    if np.any(
        converted > np.finfo(OUTPUT_DTYPE).max
    ):

        raise ValueError(
            'Converted yield exceeds Float32 range.'
        )

    # Preserve unavailable pixels as NoData.
    output = np.full(
        values.shape,
        NODATA_VALUE,
        dtype=OUTPUT_DTYPE,
    )

    output[mask] = converted.astype(
        OUTPUT_DTYPE
    )

    return output
