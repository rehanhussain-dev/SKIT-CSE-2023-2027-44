"""
build_dataset_splits.py
-----------------------
User Story 3 - Week 5: Leakage-Free Dataset Splitting & Manifest Construction.
Partitions the 75 verified LR-HR SRGAN pairs and 180 gap-annotated Sentinel-2
time-series observations by entire Rabi seasons to prevent temporal data leakage.
Outputs structured manifests for Prashant (SRGAN) and Pratik (LSTM-WOFOST).
"""

import os
import json
import argparse
from pathlib import Path
import pandas as pd

# Strict season-based partitions (zero intra-season leakage)
SRGAN_SEASON_SPLITS = {
    "train": ["2022-2023", "2023-2024"],
    "val": ["2024-2025"],
    "test": ["2025-2026"],
}

LSTM_SEASON_SPLITS = {
    "train": [
        "2016-2017", "2017-2018", "2018-2019",
        "2019-2020", "2020-2021", "2021-2022", "2022-2023"
    ],
    "val": ["2023-2024"],
    "test": ["2024-2025", "2025-2026"],
}


def classify_rabi_stage(month: int) -> str:
    if month in (10, 11):
        return "1_Sowing_Emergence"
    elif month in (12, 1):
        return "2_Vegetative_Heading"
    elif month in (2, 3, 4):
        return "3_GrainFill_Senescence"
    return "Off_Season"


def build_splits(pairs_csv: str, ts_csv: str, output_dir: str, report_out: str):
    print("=" * 72)
    print("USER STORY 3 - WEEK 5: LEAKAGE-FREE DATASET SPLIT & MANIFEST BUILDER")
    print("=" * 72)

    os.makedirs(output_dir, exist_ok=True)
    srgan_dir = os.path.join(output_dir, "srgan")
    lstm_dir = os.path.join(output_dir, "lstm")
    os.makedirs(srgan_dir, exist_ok=True)
    os.makedirs(lstm_dir, exist_ok=True)

    # 1. Process SRGAN LR-HR Pairs
    df_pairs = pd.read_csv(pairs_csv)
    df_pairs["planet_dt"] = pd.to_datetime(df_pairs["planet_date"])
    df_pairs["phenology_stage"] = df_pairs["planet_dt"].dt.month.apply(classify_rabi_stage)
    df_pairs = df_pairs.drop(columns=["planet_dt"])

    srgan_stats = {}
    print("\n[1] SRGAN Super-Resolution Splits (75 Matched LR-HR Pairs):")
    for split_name, seasons in SRGAN_SEASON_SPLITS.items():
        subset = df_pairs[df_pairs["season"].isin(seasons)].copy().reset_index(drop=True)
        subset["split"] = split_name
        out_path = os.path.join(srgan_dir, f"srgan_{split_name}.csv")
        subset.to_csv(out_path, index=False)

        stage_counts = subset["phenology_stage"].value_counts().sort_index().to_dict()
        srgan_stats[split_name] = {
            "seasons": seasons,
            "count": int(len(subset)),
            "pct": round((len(subset) / len(df_pairs)) * 100, 1) if len(df_pairs) else 0,
            "phenology_breakdown": {str(k): int(v) for k, v in stage_counts.items()},
            "manifest_path": out_path,
        }
        print(f"  {split_name.upper():5s} ({', '.join(seasons)}): {len(subset):2d} pairs ({srgan_stats[split_name]['pct']}%) -> {out_path}")

    # Save combined master SRGAN manifest
    df_pairs["split"] = df_pairs["season"].apply(
        lambda s: next((k for k, v in SRGAN_SEASON_SPLITS.items() if s in v), "unassigned")
    )
    srgan_master_path = os.path.join(srgan_dir, "srgan_all_splits.csv")
    df_pairs.to_csv(srgan_master_path, index=False)

    # 2. Process LSTM-WOFOST Time-Series Observations
    df_ts = pd.read_csv(ts_csv)
    lstm_stats = {}
    print("\n[2] LSTM-WOFOST Time-Series Splits (180 Sentinel-2 Steps):")
    for split_name, seasons in LSTM_SEASON_SPLITS.items():
        subset = df_ts[df_ts["season"].isin(seasons)].copy().reset_index(drop=True)
        subset["split"] = split_name
        out_path = os.path.join(lstm_dir, f"lstm_{split_name}.csv")
        subset.to_csv(out_path, index=False)

        lstm_stats[split_name] = {
            "seasons": seasons,
            "seasons_count": len(seasons),
            "observations": int(len(subset)),
            "pct": round((len(subset) / len(df_ts)) * 100, 1) if len(df_ts) else 0,
            "manifest_path": out_path,
        }
        print(f"  {split_name.upper():5s} ({len(seasons)} seasons): {len(subset):3d} obs ({lstm_stats[split_name]['pct']}%) -> {out_path}")

    # Save combined master LSTM manifest
    df_ts["split"] = df_ts["season"].apply(
        lambda s: next((k for k, v in LSTM_SEASON_SPLITS.items() if s in v), "unassigned")
    )
    lstm_master_path = os.path.join(lstm_dir, "lstm_all_splits.csv")
    df_ts.to_csv(lstm_master_path, index=False)

    # Integrity check: ensure zero season overlap between train, val, and test
    assert set(SRGAN_SEASON_SPLITS["train"]).isdisjoint(SRGAN_SEASON_SPLITS["val"])
    assert set(SRGAN_SEASON_SPLITS["train"]).isdisjoint(SRGAN_SEASON_SPLITS["test"])
    assert set(LSTM_SEASON_SPLITS["train"]).isdisjoint(LSTM_SEASON_SPLITS["val"])
    assert set(LSTM_SEASON_SPLITS["train"]).isdisjoint(LSTM_SEASON_SPLITS["test"])

    summary = {
        "leakage_verification": "PASSED (strict Rabi-season isolation across train/val/test)",
        "srgan_splits": srgan_stats,
        "lstm_splits": lstm_stats,
    }

    os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
    with open(report_out, "w") as jf:
        json.dump(summary, jf, indent=2)

    print("\n" + "=" * 72)
    print(f"Leakage check:       PASSED (zero cross-season overlap)")
    print(f"Split summary saved: {report_out}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Week 5 leakage-free dataset split manifests")
    parser.add_argument(
        "--pairs_csv",
        type=str,
        default=str(Path.home() / "Documents" / "my-srgan-data" / "srgan_candidate_pairs.csv"),
    )
    parser.add_argument(
        "--ts_csv",
        type=str,
        default=str(Path.home() / "Documents" / "my-srgan-data" / "s2_timeseries_qa_annotated.csv"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path.home() / "Documents" / "my-srgan-data" / "manifests"),
    )
    parser.add_argument("--report_out", type=str, default="data/week5_splits_report.json")
    args = parser.parse_args()

    build_splits(args.pairs_csv, args.ts_csv, args.output_dir, args.report_out)