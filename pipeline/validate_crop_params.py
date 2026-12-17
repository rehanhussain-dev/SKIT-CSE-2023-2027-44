"""
validate_crop_params.py
-----------------------
User Story 4 - Week 2: ICAR-DRMR / GCES 2026 Crop Parameter Schema Validator.
Checks required columns, numeric bounds, yield ordering, and stress thresholds.
"""

import os
import json
import argparse
import pandas as pd

REQUIRED_COLUMNS = [
    "crop_name",
    "variety_type",
    "source_ref",
    "region_district",
    "sowing_window_start",
    "sowing_window_end",
    "maturity_days_min",
    "maturity_days_max",
    "benchmark_yield_t_ha",
    "potential_yield_t_ha",
    "salinity_ec_threshold_ds_m",
    "heat_stress_temp_c",
]


def validate_crop_params(csv_path: str, report_out: str):
    df = pd.read_csv(csv_path)
    issues = []

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    if not missing_cols:
        for idx, row in df.iterrows():
            label = f"Row {idx} ({row['crop_name']})"
            if row["maturity_days_min"] > row["maturity_days_max"]:
                issues.append(f"{label}: maturity_days_min > maturity_days_max")
            if row["benchmark_yield_t_ha"] <= 0 or row["potential_yield_t_ha"] <= 0:
                issues.append(f"{label}: yield values must be > 0")
            if row["benchmark_yield_t_ha"] > row["potential_yield_t_ha"]:
                issues.append(f"{label}: benchmark_yield_t_ha exceeds potential_yield_t_ha")
            if not (0.5 <= row["salinity_ec_threshold_ds_m"] <= 20.0):
                issues.append(f"{label}: salinity_ec_threshold_ds_m out of realistic range [0.5, 20.0]")
            if not (15.0 <= row["heat_stress_temp_c"] <= 48.0):
                issues.append(f"{label}: heat_stress_temp_c out of realistic range [15.0, 48.0]")

    summary = {
        "input_file": csv_path,
        "records_checked": int(len(df)),
        "status": "PASSED" if not issues else "FLAGGED",
        "issues": issues,
    }

    os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
    with open(report_out, "w") as jf:
        json.dump(summary, jf, indent=2)

    print("=" * 68)
    print("USER STORY 4 - WEEK 2: CROP PARAMETER VALIDATION")
    print("=" * 68)
    print(f"Records checked: {len(df)}")
    print(f"Status:          {summary['status']}")
    if issues:
        for i in issues:
            print(f"  - {i}")
    print(f"Report saved to: {report_out}")
    print("=" * 68)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate normalized crop parameter records")
    parser.add_argument(
        "--csv_path",
        type=str,
        default="data/crop_params/processed/rabi_crop_parameters_2026.csv",
    )
    parser.add_argument(
        "--report_out",
        type=str,
        default="data/crop_params/week2_crop_params_report.json",
    )
    args = parser.parse_args()
    validate_crop_params(args.csv_path, args.report_out)
