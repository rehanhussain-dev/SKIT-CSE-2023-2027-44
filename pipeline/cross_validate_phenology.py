"""
cross_validate_phenology.py
---------------------------
User Story 4 - Week 3: Cross-Validate Crop Parameters Against Sentinel-2 Phenology.
Compares Rabi season observation spans and peak NDVI timing in
s2_timeseries_qa_annotated.csv against rabi_crop_parameters_2026.csv.
"""

import os
import json
import argparse
from pathlib import Path
import pandas as pd


def find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


def run_cross_validation(ts_csv: str, params_csv: str, report_out: str):
    df_ts = pd.read_csv(ts_csv)
    df_params = pd.read_csv(params_csv)

    date_col = find_col(df_ts, ["date", "acquisition_date", "obs_date", "timestamp"])
    season_col = find_col(df_ts, ["season", "rabi_season", "year_season"])
    ndvi_col = find_col(df_ts, ["ndvi_mean", "NDVI_mean", "ndvi", "NDVI"])

    df_ts[date_col] = pd.to_datetime(df_ts[date_col])
    df_ts = df_ts.sort_values([season_col, date_col]).reset_index(drop=True)

    # Reference envelope across all crops in rabi_crop_parameters_2026.csv
    min_maturity = int(df_params["maturity_days_min"].min())
    max_maturity = int(df_params["maturity_days_max"].max())

    season_summaries = []
    for season, grp in df_ts.groupby(season_col):
        start_dt = grp[date_col].min()
        end_dt = grp[date_col].max()
        span_days = int((end_dt - start_dt).days)
        peak_idx = grp[ndvi_col].idxmax()
        peak_row = grp.loc[peak_idx]
        peak_dt = peak_row[date_col]
        peak_ndvi = float(peak_row[ndvi_col])
        days_to_peak = int((peak_dt - start_dt).days)

        in_window = min_maturity <= span_days <= (max_maturity + 35)
        season_summaries.append({
            "season": str(season),
            "obs_count": int(len(grp)),
            "first_obs_date": start_dt.strftime("%Y-%m-%d"),
            "peak_ndvi_date": peak_dt.strftime("%Y-%m-%d"),
            "last_obs_date": end_dt.strftime("%Y-%m-%d"),
            "peak_ndvi": round(peak_ndvi, 4),
            "days_to_peak": days_to_peak,
            "observed_span_days": span_days,
            "duration_flag": "OK" if in_window else "CHECK_BOUNDARY",
        })

    # Per-crop check
    crop_checks = []
    avg_span = sum(s["observed_span_days"] for s in season_summaries) / len(season_summaries)
    for _, row in df_params.iterrows():
        crop_checks.append({
            "crop_name": row["crop_name"],
            "sowing_window": f"{row['sowing_window_start']} to {row['sowing_window_end']}",
            "expected_maturity_days": f"{int(row['maturity_days_min'])}-{int(row['maturity_days_max'])}",
            "mean_observed_s2_span_days": round(avg_span, 1),
            "source_ref": row["source_ref"],
        })

    report = {
        "ts_source": ts_csv,
        "params_source": params_csv,
        "seasons_analyzed": len(season_summaries),
        "maturity_envelope_days": [min_maturity, max_maturity],
        "season_phenology": season_summaries,
        "crop_parameter_alignment": crop_checks,
        "status": "COMPLETED",
    }

    os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
    with open(report_out, "w") as jf:
        json.dump(report, jf, indent=2)

    print("=" * 72)
    print("USER STORY 4 - WEEK 3: S2 PHENOLOGY vs CROP PARAMETER CROSS-VALIDATION")
    print("=" * 72)
    print(f"Seasons analyzed: {len(season_summaries)}")
    print(f"Maturity envelope (from CSV): {min_maturity}–{max_maturity} days\n")
    print(f"{'Season':<12} {'Obs':>4} {'Start':<11} {'Peak NDVI':<11} {'PeakVal':>7} {'Span(d)':>7}  {'Flag'}")
    print("-" * 72)
    for s in season_summaries:
        print(
            f"{s['season']:<12} {s['obs_count']:>4} {s['first_obs_date']:<11} "
            f"{s['peak_ndvi_date']:<11} {s['peak_ndvi']:>7.3f} {s['observed_span_days']:>7}  "
            f"{s['duration_flag']}"
        )
    print("\nReport saved to:", report_out)
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-validate crop parameters against S2 phenology")
    parser.add_argument(
        "--ts_csv",
        type=str,
        default=str(Path.home() / "Documents" / "my-srgan-data" / "s2_timeseries_qa_annotated.csv"),
    )
    parser.add_argument(
        "--params_csv",
        type=str,
        default="data/crop_params/processed/rabi_crop_parameters_2026.csv",
    )
    parser.add_argument(
        "--report_out",
        type=str,
        default="data/crop_params/week3_phenology_xval_report.json",
    )
    args = parser.parse_args()
    run_cross_validation(args.ts_csv, args.params_csv, args.report_out)