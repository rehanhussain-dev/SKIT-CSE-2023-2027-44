
"""
Convert NASA POWER daily weather data into PCSE-compatible CSV.

Supports the original 2025-2026 weather dataset and historical
weather datasets for experimental WOFOST simulations.

NASA POWER is a development weather source.
Final project weather should use IMD data where available.
"""

import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from pcse.util import reference_ET
from pcse.util import vap_from_relhum


PROJECT_ROOT = Path(__file__).resolve().parents[2]

WEATHER_DIR = PROJECT_ROOT / "wofost" / "weather"

RAW_FILE = (
    WEATHER_DIR / "raw" / "nasa_power_wheat_2025_26.json"
)

RH_FILE = (
    WEATHER_DIR / "raw" / "nasa_power_rh2m_wheat_2025_26.json"
)

PROCESSED_DIR = WEATHER_DIR / "processed"

OUTPUT_FILE = (
    PROCESSED_DIR / "nasa_power_wheat_2025_26.csv"
)

# Existing development field configuration.
LATITUDE = 28.04996394302817
LONGITUDE = 75.12877653515253
ELEVATION = 339.73

# Development coefficients, not locally calibrated.
ANGSTA = 0.25
ANGSTB = 0.50

EXPECTED_UNITS = {
    "T2M": "C",
    "T2M_MIN": "C",
    "T2M_MAX": "C",
    "PRECTOTCORR": "mm/day",
    "ALLSKY_SFC_SW_DWN": "MJ/m^2/day",
    "WS2M": "m/s",
    "RH2M": "%",
}


def load_raw_weather(path=RAW_FILE):

    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_relative_humidity(path=RH_FILE):

    return load_raw_weather(path)


def validate_location(data):

    coordinates = data["geometry"]["coordinates"]

    if not math.isclose(
        coordinates[0], LONGITUDE, abs_tol=0.001
    ):
        raise ValueError("Unexpected weather longitude.")

    if not math.isclose(
        coordinates[1], LATITUDE, abs_tol=0.001
    ):
        raise ValueError("Unexpected weather latitude.")

    if data["header"]["time_standard"] != "LST":
        raise ValueError("Expected local solar time (LST).")


def validate_parameter(data, parameter, expected_dates):

    actual_unit = data["parameters"][parameter]["units"]

    if actual_unit != EXPECTED_UNITS[parameter]:
        raise ValueError(
            f"Unexpected units for {parameter}: {actual_unit}"
        )

    values = data["properties"]["parameter"][parameter]

    if set(values) != expected_dates:
        raise ValueError(
            f"Missing or extra dates in {parameter}"
        )

    fill_value = data["header"]["fill_value"]

    for day, value in values.items():

        if not math.isfinite(value) or value == fill_value:
            raise ValueError(
                f"Invalid weather value: {parameter}, {day}"
            )

    return values


def prepare_weather(raw_file, rh_file=None):

    data = load_raw_weather(raw_file)

    validate_location(data)

    header = data["header"]

    start = datetime.strptime(
        header["start"], "%Y%m%d"
    ).date()

    end = datetime.strptime(
        header["end"], "%Y%m%d"
    ).date()

    if end < start:
        raise ValueError("Invalid weather date range.")

    dates = [
        (start + timedelta(days=i)).strftime("%Y%m%d")
        for i in range((end - start).days + 1)
    ]

    expected_dates = set(dates)

    parameters = {}

    for parameter in EXPECTED_UNITS:

        if parameter == "RH2M":
            continue

        parameters[parameter] = validate_parameter(
            data,
            parameter,
            expected_dates,
        )

    # Historical JSON may already contain relative humidity.
    if rh_file is not None:

        rh_data = load_relative_humidity(rh_file)
        validate_location(rh_data)

    elif "RH2M" in data["properties"]["parameter"]:

        rh_data = data

    else:

        raise ValueError(
            "Relative humidity is missing. Provide --rh."
        )

    humidity = validate_parameter(
        rh_data,
        "RH2M",
        expected_dates,
    )

    weather_data = []

    for day_key in dates:

        day = datetime.strptime(
            day_key, "%Y%m%d"
        ).date()

        temp = parameters["T2M"][day_key]

        tmin = parameters["T2M_MIN"][day_key]
        tmax = parameters["T2M_MAX"][day_key]

        rh = humidity[day_key]

        rain_mm = parameters["PRECTOTCORR"][day_key]

        radiation_mj = (
            parameters["ALLSKY_SFC_SW_DWN"][day_key]
        )

        wind = parameters["WS2M"][day_key]

        # Physical consistency checks.
        if not tmin <= temp <= tmax:
            raise ValueError(
                f"Invalid temperature ordering: {day}"
            )

        if not 0 <= rh <= 100:
            raise ValueError(
                f"Invalid relative humidity: {day}"
            )

        if min(rain_mm, radiation_mj, wind) < 0:
            raise ValueError(
                f"Negative weather variable: {day}"
            )

        # Convert source measurements into PCSE units.
        rain_cm = rain_mm * 0.1

        irrad = radiation_mj * 1_000_000

        vap_kpa = vap_from_relhum(rh, temp)
        vap_hpa = vap_kpa * 10.0

        # Reference evapotranspiration in mm/day.
        e0_mm, es0_mm, et0_mm = reference_ET(
            DAY=day,
            LAT=LATITUDE,
            ELEV=ELEVATION,
            TMIN=tmin,
            TMAX=tmax,
            IRRAD=irrad,
            VAP=vap_hpa,
            WIND=wind,
            ANGSTA=ANGSTA,
            ANGSTB=ANGSTB,
        )

        record = {
            "DAY": day.isoformat(),
            "TMIN": tmin,
            "TMAX": tmax,
            "RAIN": rain_cm,
            "IRRAD": irrad,
            "VAP": vap_hpa,
            "WIND": wind,
            "E0": e0_mm * 0.1,
            "ES0": es0_mm * 0.1,
            "ET0": et0_mm * 0.1,
        }

        if not all(
            math.isfinite(value)
            for key, value in record.items()
            if key != "DAY"
        ):
            raise ValueError(
                f"Invalid processed weather value: {day}"
            )

        if min(
            record["E0"],
            record["ES0"],
            record["ET0"],
            record["VAP"],
        ) < 0:
            raise ValueError(
                f"Negative derived weather value: {day}"
            )

        weather_data.append(record)

    df = pd.DataFrame(weather_data)

    if len(df) != len(expected_dates):
        raise ValueError("Unexpected processed record count.")

    if df["DAY"].duplicated().any():
        raise ValueError("Duplicate processed weather dates.")

    return df


def main():

    parser = argparse.ArgumentParser(
        description="Prepare NASA POWER weather for WOFOST."
    )

    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="NASA POWER raw weather JSON.",
    )

    parser.add_argument(
        "--rh",
        type=Path,
        default=None,
        help="Optional separate relative humidity JSON.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination processed weather CSV.",
    )

    args = parser.parse_args()

    custom_input = (
        args.raw is not None or args.rh is not None
    )

    if custom_input and args.output is None:
        parser.error(
            "Custom inputs require --output."
        )

    raw_file = args.raw or RAW_FILE

    if args.raw is None:
        rh_file = args.rh or RH_FILE
    else:
        rh_file = args.rh

    output_file = args.output or OUTPUT_FILE

    if args.output is not None:

        if output_file.resolve() == OUTPUT_FILE.resolve():
            parser.error(
                "Use a separate experimental output file."
            )

        if output_file.exists():
            parser.error(
                f"Output already exists: {output_file}"
            )

    df = prepare_weather(raw_file, rh_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserve legacy default behavior.
    # Custom outputs must never overwrite existing files.
    mode = "x" if args.output is not None else "w"

    df.to_csv(
        output_file,
        index=False,
        mode=mode,
    )

    print("\nNASA POWER WEATHER PREPARATION")
    print("-" * 45)
    print("Raw source:", raw_file)
    print("Humidity source:", rh_file or raw_file)
    print("Processed records:", len(df))
    print("First date:", df["DAY"].iloc[0])
    print("Last date:", df["DAY"].iloc[-1])
    print("Duplicate dates:", df["DAY"].duplicated().sum())
    print("Missing values:", df.isna().sum().sum())
    print("Weather source: NASA POWER")
    print("Usage: Experimental WOFOST simulations")

    print("\nWEATHER STATISTICS:")
    print(df.describe().round(4).to_string())

    print("\nFIRST FIVE RECORDS:")
    print(df.head().to_string(index=False))

    print("\nOutput:", output_file)
    print("WEATHER PREPARATION: PASS")


if __name__ == "__main__":
    main()
