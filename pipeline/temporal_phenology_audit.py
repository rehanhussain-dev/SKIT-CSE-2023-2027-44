"""
temporal_phenology_audit.py
---------------------------
User Story 3 - Week 4: Temporal Consistency & Phenology Gap Analysis.
Audits seasonal sampling density, flags multi-week winter cloud/fog observation gaps
in the Sentinel-2 time series, checks phenological stage coverage across the 75 matched
LR-HR SRGAN pairs, and exports a gap-annotated time series for LSTM training.
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MAX_NORMAL_GAP_DAYS = 14  # Flag gaps longer than 2 weeks as extended cloud/fog windows


def classify_rabi_stage(month: int) -> str:
    """Maps calendar month to Rajasthan Rabi crop phenological stages."""
    if month in (10, 11):
        return "1_Sowing_Emergence"
    elif month in (12, 1):
        return "2_Vegetative_Heading"
    elif month in (2, 3, 4):
        return "3_GrainFill_Senescence"
    return "Off_Season"


def run_week4_audit(timeseries_csv: str, pairs_csv: str, report_out: str, annotated_csv_out: str):
    print("=" * 72)
    print("USER STORY 3 - WEEK 4: TEMPORAL CONSISTENCY & PHENOLOGY GAP AUDIT")
    print("=" * 72)

    df_ts = pd.read_csv(timeseries_csv)
    df_ts["date_dt"] = pd.to_datetime(df_ts["date"])
    df_ts = df_ts.sort_values("date_dt").reset_index(drop=True)
    df_ts["phenology_stage"] = df_ts["date_dt"].dt.month.apply(classify_rabi_stage)

    # Calculate intra-season observation intervals (days since previous capture in same season)
    df_ts["days_since_prev_obs"] = df_ts.groupby("season")["date_dt"].diff().dt.days.fillna(0).astype(int)
    df_ts["extended_gap_flag"] = df_ts["days_since_prev_obs"] > MAX_NORMAL_GAP_DAYS

    # Save annotated time series for Pratik's LSTM sequence padding/masking
    os.makedirs(os.path.dirname(os.path.abspath(annotated_csv_out)), exist_ok=True)
    df_export = df_ts.drop(columns=["date_dt"])
    df_export.to_csv(annotated_csv_out, index=False)

    # Summarize S2 seasonal coverage & gaps
    season_summary = {}
    print("\n[1] Sentinel-2 Time-Series Coverage & Cloud Gaps (180 Steps):")
    for season, grp in df_ts.groupby("season"):
        gaps = grp[grp["extended_gap_flag"]]
        max_gap = int(grp["days_since_prev_obs"].max())
        mean_ndvi_peak = float(grp["ndvi_max"].max())
        season_summary[season] = {
            "observations": int(len(grp)),
            "max_intra_season_gap_days": max_gap,
            "extended_gaps_count": int(len(gaps)),
            "peak_ndvi": round(mean_ndvi_peak, 4),
        }
        print(
            f"  {season}: {len(grp):2d} obs | Max Gap: {max_gap:2d}d | "
            f"Gaps >{MAX_NORMAL_GAP_DAYS}d: {len(gaps)} | Peak NDVI: {mean_ndvi_peak:.3f}"
        )

    # Audit the 75 Matched LR-HR SRGAN Pairs across Seasons and Growth Stages
    df_pairs = pd.read_csv(pairs_csv)
    df_pairs["planet_dt"] = pd.to_datetime(df_pairs["planet_date"])
    df_pairs["phenology_stage"] = df_pairs["planet_dt"].dt.month.apply(classify_rabi_stage)

    pairs_by_season = df_pairs["season"].value_counts().sort_index().to_dict()
    pairs_by_stage = df_pairs["phenology_stage"].value_counts().sort_index().to_dict()

    print(f"\n[2] Matched SRGAN LR-HR Pairs Distribution ({len(df_pairs)} Total Pairs):")
    print("  By Rabi Season:")
    for s, count in pairs_by_season.items():
        print(f"    - {s}: {count} pairs")

    print("  By Phenological Stage:")
    for stage, count in pairs_by_stage.items():
        pct = (count / len(df_pairs)) * 100 if len(df_pairs) else 0
        print(f"    - {stage}: {count} pairs ({pct:.1f}%)")

    # Save JSON report
    extended_gap_records = df_ts[df_ts["extended_gap_flag"]][
        ["season", "date", "days_since_prev_obs", "phenology_stage"]
    ].to_dict(orient="records")

    summary = {
        "total_s2_observations": int(len(df_ts)),
        "max_normal_gap_threshold_days": MAX_NORMAL_GAP_DAYS,
        "total_extended_gaps": int(df_ts["extended_gap_flag"].sum()),
        "extended_gap_events": extended_gap_records,
        "s2_seasonal_breakdown": season_summary,
        "matched_srgan_pairs_total": int(len(df_pairs)),
        "srgan_pairs_by_season": {str(k): int(v) for k, v in pairs_by_season.items()},
        "srgan_pairs_by_phenology_stage": {str(k): int(v) for k, v in pairs_by_stage.items()},
    }

    os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
    with open(report_out, "w") as jf:
        json.dump(summary, jf, indent=2)

    print("\n" + "=" * 72)
    print(f"Temporal audit report saved to:    {report_out}")
    print(f"Gap-annotated LSTM CSV saved to:   {annotated_csv_out}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Week 4 temporal and phenology gap audit")
    parser.add_argument(
        "--timeseries_csv",
        type=str,
        default=str(Path.home() / "Documents" / "my-srgan-data" / "s2_vegetation_indices_timeseries.csv"),
    )
    parser.add_argument(
        "--pairs_csv",
        type=str,
        default=str(Path.home() / "Documents" / "my-srgan-data" / "srgan_candidate_pairs.csv"),
    )
    parser.add_argument("--report_out", type=str, default="data/week4_temporal_report.json")
    parser.add_argument(
        "--annotated_csv_out",
        type=str,
        default=str(Path.home() / "Documents" / "my-srgan-data" / "s2_timeseries_qa_annotated.csv"),
    )
    args = parser.parse_args()

    run_week4_audit(args.timeseries_csv, args.pairs_csv, args.report_out, args.annotated_csv_out)