
"""
Generate historical WOFOST trajectories for experimental
physics-informed LSTM development.

Crop identity, cultivar, sowing dates and management are
hypothetical assumptions, not verified field observations.

Only training and validation seasons are simulated here.
"""

import csv
import math
import hashlib
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

from pcse.models import Wofost72_PP

from run_wheat_test import (
    ParameterProvider,
    YAMLCropDataProvider,
    load_soil,
    load_site,
    VHRWeatherProvider,
    AGROMANAGEMENT,
    Wofost72_WLP_CWB,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

WEATHER_FILE = (
    PROJECT_ROOT
    / "wofost"
    / "weather"
    / "processed"
    / "nasa_power_historical_2016_2024.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "wofost"
    / "outputs"
    / "historical_scenarios"
)

CROP = "wheat"
CULTIVAR = "Winter_wheat_107"

SEASON_SPLITS = {
    "train": list(range(2016, 2023)),
    "validation": [2023],
}

PRODUCTION_MODES = {
    "potential": Wofost72_PP,
    "water_limited": Wofost72_WLP_CWB,
}

PHYSICAL_VARIABLES = [
    "DVS",
    "LAI",
    "TAGP",
    "TWLV",
    "TWST",
    "TWSO",
]


def build_agromanagement(year):

    start = date(year, 11, 15)
    end = date(year + 1, 5, 31)

    config = deepcopy(
        AGROMANAGEMENT["AgroManagement"][0][
            date(2025, 11, 15)
        ]
    )

    config["CropCalendar"].update(
        crop_start_date=start,
        crop_end_date=end,
    )

    return {
        "AgroManagement": [
            {start: config}
        ]
    }


def validate_trajectory(rows, expected_start, expected_end):

    if not rows:
        raise ValueError("Empty simulation output.")

    days = [row["day"] for row in rows]

    if days[0] != expected_start:
        raise ValueError("Unexpected simulation start.")

    if days[-1] > expected_end:
        raise ValueError("Simulation exceeds weather window.")

    if len(days) != len(set(days)):
        raise ValueError("Duplicate simulation dates.")

    for previous, current in zip(days, days[1:]):

        if current - previous != timedelta(days=1):
            raise ValueError("Noncontinuous simulation dates.")

    max_balance_error = 0.0

    for row in rows:

        for variable in PHYSICAL_VARIABLES:

            value = row[variable]

            if value is None or not math.isfinite(value):
                raise ValueError(
                    f"Invalid {variable} on {row['day']}"
                )

            # DVS may be negative before crop emergence.
            if variable != "DVS" and value < -1e-8:
                raise ValueError(
                    f"Negative {variable} on {row['day']}"
                )

        balance_error = abs(
            row["TAGP"]
            - row["TWLV"]
            - row["TWST"]
            - row["TWSO"]
        )

        max_balance_error = max(
            max_balance_error,
            balance_error,
        )

        if balance_error > 1e-5:
            raise ValueError(
                f"Biomass imbalance on {row['day']}"
            )

        if row["TWSO"] > row["TAGP"] + 1e-5:
            raise ValueError(
                f"Storage biomass exceeds TAGP on {row['day']}"
            )

    for previous, current in zip(rows, rows[1:]):

        if current["DVS"] < previous["DVS"] - 1e-8:
            raise ValueError("Decreasing development stage.")

        if current["TWSO"] < previous["TWSO"] - 1e-5:
            raise ValueError("Decreasing storage biomass.")

    return max_balance_error


def run_simulation(year, model_class, weather):

    crop = YAMLCropDataProvider()
    crop.set_active_crop(CROP, CULTIVAR)

    params = ParameterProvider(
        cropdata=crop,
        soildata=load_soil(),
        sitedata=load_site(),
    )

    model = model_class(
        params,
        weather,
        build_agromanagement(year),
    )

    model.run_till_terminate()

    return model.get_output()


def summarize(
    season,
    split,
    mode,
    rows,
    balance_error,
    weather_hash,
):

    first = rows[0]
    final = rows[-1]

    maturity_reached = final["DVS"] >= 2.0

    anthesis = next(
        (
            row["day"]
            for row in rows
            if row["DVS"] >= 1.0
        ),
        None,
    )

    harvest_index = (
        final["TWSO"] / final["TAGP"]
        if final["TAGP"] > 0
        else 0.0
    )

    elapsed_days = (
        final["day"] - first["day"]
    ).days

    return {
        "field_id": "farmA",
        "season": season,
        "split": split,
        "production_mode": mode,
        "crop": CROP,
        "cultivar": CULTIVAR,
        "crop_identity_status": "unverified",
        "management_status": "hypothetical",
        "weather_source": "NASA POWER",
        "weather_sha256": weather_hash,
        "data_status": "experimental_simulation",
        "verified_field_target": False,
        "assumed_sowing_date": first["day"],
        "anthesis_date": anthesis,
        "last_date": final["day"],
        "daily_records": len(rows),
        "elapsed_days": elapsed_days,
        "final_DVS": final["DVS"],
        "maturity_reached": maturity_reached,
        "within_provisional_maturity_envelope": (
            maturity_reached
            and 115 <= elapsed_days <= 140
        ),
        "max_LAI": max(
            row["LAI"] for row in rows
        ),
        "final_TAGP_kg_ha": final["TAGP"],
        "final_TWSO_kg_ha": final["TWSO"],
        "harvest_index": harvest_index,
        "max_biomass_balance_error": balance_error,
    }


def write_csv(path, rows):

    with path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Experimental output already exists: {OUTPUT_DIR}"
        )

    weather = VHRWeatherProvider(WEATHER_FILE)

    weather_hash = hashlib.sha256(
        WEATHER_FILE.read_bytes()
    ).hexdigest()

    trajectories = {}
    summaries = []

    print("HISTORICAL WOFOST SCENARIOS")
    print("-" * 60)
    print("Weather:", WEATHER_FILE)
    print("Weather SHA-256:", weather_hash)
    print("Crop identity: UNVERIFIED")
    print("Management: HYPOTHETICAL")

    for split, years in SEASON_SPLITS.items():

        for year in years:

            season = f"{year}-{year + 1}"

            start = date(year, 11, 15)
            end = date(year + 1, 5, 31)

            if (
                start < weather.first_date
                or end > weather.last_date
            ):
                raise ValueError(
                    f"Insufficient weather for {season}"
                )

            for mode, model_class in (
                PRODUCTION_MODES.items()
            ):

                rows = run_simulation(
                    year,
                    model_class,
                    weather,
                )

                balance_error = validate_trajectory(
                    rows,
                    start,
                    end,
                )

                summary = summarize(
                    season,
                    split,
                    mode,
                    rows,
                    balance_error,
                    weather_hash,
                )

                filename = (
                    f"wheat_{season}_{mode}_daily.csv"
                )

                summary["trajectory_file"] = filename

                trajectories[filename] = rows
                summaries.append(summary)

                print(
                    f"{season} | {split} | {mode} | "
                    f"Days: {len(rows)} | "
                    f"DVS: {summary['final_DVS']:.3f} | "
                    f"TWSO: "
                    f"{summary['final_TWSO_kg_ha']:.2f} | "
                    f"HI: {summary['harvest_index']:.4f} | "
                    f"Maturity: "
                    f"{summary['maturity_reached']}"
                )

    # Write only after all structural checks succeed.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    for filename, rows in trajectories.items():

        write_csv(
            OUTPUT_DIR / filename,
            rows,
        )

    write_csv(
        OUTPUT_DIR / "historical_scenario_summary.csv",
        summaries,
    )

    print("\nSIMULATION SUMMARY")
    print("-" * 60)

    print("Training seasons:", len(SEASON_SPLITS["train"]))

    print(
        "Validation seasons:",
        len(SEASON_SPLITS["validation"]),
    )

    print("Test seasons: 0")
    print("Total scenarios:", len(summaries))

    print(
        "Total daily records:",
        sum(len(rows) for rows in trajectories.values()),
    )

    print(
        "Scenarios reaching maturity:",
        sum(row["maturity_reached"] for row in summaries),
    )

    print(
        "Scenarios within provisional maturity envelope:",
        sum(
            row["within_provisional_maturity_envelope"]
            for row in summaries
        ),
    )

    print(
        "Maximum biomass balance error:",
        max(
            row["max_biomass_balance_error"]
            for row in summaries
        ),
    )

    print("Verified field targets: 0")
    print("Output directory:", OUTPUT_DIR)

    print("HISTORICAL STRUCTURAL CHECKS: PASS")
    print("BIOLOGICAL CALIBRATION: PENDING")


if __name__ == "__main__":
    main()
