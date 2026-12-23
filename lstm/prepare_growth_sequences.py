import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "s2_field_vegetation_indices_timeseries.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "lstm" / "growth_sequences.pt"
)

METADATA_FILE = (
    PROJECT_ROOT / "lstm" / "growth_sequences_metadata.csv"
)

SEQUENCE_LENGTH = 4
MIN_VALID_COVERAGE = 0.80
FORECAST_DAYS = 7

NATIVE_SOURCE_TYPE = "Sentinel-2 nominal 10m export"

VEGETATION_FEATURES = [
    "ndvi_mean",
    "ndre_mean",
    "si_mean",
]

TEMPORAL_FEATURES = [
    "days_since_season_start",
    "days_since_previous_observation",
]

FEATURE_PROFILES = {
    "full": [
        "ndvi_mean",
        "ndre_mean",
        "si_mean",
    ],
    "ndvi-only": [
        "ndvi_mean",
    ],
}

# Preserve the original default feature configuration.
FEATURE_COLUMNS = [
    *VEGETATION_FEATURES,
    *TEMPORAL_FEATURES,
]

SEASON_SPLITS = {
    "train": [
        "2016-2017",
        "2017-2018",
        "2018-2019",
        "2019-2020",
        "2020-2021",
        "2021-2022",
    ],
    "validation": [
        "2022-2023",
        "2023-2024",
    ],
    "test": [
        "2024-2025",
        "2025-2026",
    ],
}


# Optional team-wide split; retain the original as the default.
SHARED_SEASON_SPLITS = {
    "train": [*SEASON_SPLITS["train"], "2022-2023"],
    "validation": ["2023-2024"],
    "test": list(SEASON_SPLITS["test"]),
}


def load_observations(
    input_file=INPUT_FILE,
    expected_source_type=NATIVE_SOURCE_TYPE,
    vegetation_features=None,
    season_splits=None,
    require_shared_metadata=False,
):

    if season_splits is None:
        season_splits = SEASON_SPLITS

    if vegetation_features is None:
        vegetation_features = VEGETATION_FEATURES

    vegetation_features = list(vegetation_features)

    if "ndvi_mean" not in vegetation_features:
        raise ValueError(
            "NDVI is required for the prediction target."
        )

    input_file = Path(input_file)

    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    df = pd.read_csv(input_file)

    required = [
        "field_id",
        "date",
        "season",
        "valid_coverage",
        "quality_pass",
        "source_file",
        "source_type",
        "crop_identity",
        *vegetation_features,
    ]

    if require_shared_metadata:
        required.append("split")

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.empty:
        raise ValueError("Empty observation dataset.")

    # Require traceable source information.
    for col in [
        "source_file",
        "source_type",
        "crop_identity",
    ]:

        values = (
            df[col]
            .astype("string")
            .str.strip()
        )

        if values.fillna("").eq("").any():
            raise ValueError(
                f"Missing provenance information: {col}"
            )

    # Prevent accidental mixing of different sources.
    source_types = set(
        df["source_type"]
        .astype("string")
        .str.strip()
    )

    if source_types != {expected_source_type}:
        raise ValueError(
            f"Unexpected observation sources: {source_types}. "
            f"Expected: {expected_source_type}"
        )

    df["date"] = pd.to_datetime(
        df["date"], errors="raise"
    )

    df["valid_coverage"] = pd.to_numeric(
        df["valid_coverage"], errors="raise"
    )

    quality = (
        df["quality_pass"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not quality.isin(["true", "false"]).all():
        raise ValueError("Invalid quality flags.")

    accepted = df[
        (quality == "true")
        & (
            df["valid_coverage"]
            >= MIN_VALID_COVERAGE
        )
    ].copy()

    # Validate only the selected vegetation features.
    for col in vegetation_features:

        accepted[col] = pd.to_numeric(
            accepted[col], errors="raise"
        )

    if accepted.empty:
        raise ValueError("No accepted observations.")

    if accepted[required].isna().any().any():
        raise ValueError("Missing accepted values.")

    if not np.isfinite(
        accepted[vegetation_features].to_numpy()
    ).all():
        raise ValueError("Invalid vegetation values.")

    if accepted.duplicated(
        ["field_id", "season", "date"]
    ).any():
        raise ValueError("Duplicate observations.")

    if not accepted["valid_coverage"].between(
        0, 1
    ).all():
        raise ValueError("Invalid coverage values.")

    if not accepted["ndvi_mean"].between(
        -1, 1
    ).all():
        raise ValueError("NDVI outside valid range.")

    known_seasons = {
        season
        for seasons in season_splits.values()
        for season in seasons
    }

    if not set(accepted["season"]).issubset(
        known_seasons
    ):
        raise ValueError("Unexpected season detected.")

    if require_shared_metadata:
        # Rehan uses "val"; the LSTM uses "validation".
        expected = {
            season: split
            for split, seasons in season_splits.items()
            for season in seasons
        }
        declared = (
            accepted["split"].astype("string").str.strip()
            .replace({"val": "validation"})
        )
        if not declared.eq(accepted["season"].map(expected)).fillna(False).all():
            raise ValueError("Shared partition metadata disagrees with season policy.")

    return accepted.sort_values(
        ["field_id", "season", "date"]
    ).reset_index(drop=True)


def create_sequences(
    df,
    split,
    feature_columns=None,
    season_splits=None,
):

    if season_splits is None:
        season_splits = SEASON_SPLITS

    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    sequences = []
    targets = []
    metadata = []

    subset = df[
        df["season"].isin(season_splits[split])
    ]

    groups = subset.groupby(
        ["field_id", "season"], sort=True
    )

    for (field_id, season), group in groups:

        group = group.sort_values(
            "date"
        ).reset_index(drop=True)

        season_year = int(season.split("-")[0])

        # Calendar reference, not actual sowing date.
        season_start = pd.Timestamp(
            year=season_year,
            month=10,
            day=1,
        )

        for start in range(
            len(group) - SEQUENCE_LENGTH
        ):

            end = start + SEQUENCE_LENGTH

            window = group.iloc[start:end].copy()
            target = group.iloc[end]

            last_date = window["date"].iloc[-1]

            forecast_gap = (
                target["date"] - last_date
            ).days

            # Predict the next scheduled weekly composite.
            if forecast_gap != FORECAST_DAYS:
                continue

            window["days_since_season_start"] = (
                window["date"] - season_start
            ).dt.days

            window["days_since_previous_observation"] = (
                window["date"]
                .diff()
                .dt.days
                .fillna(0)
            )

            # Zero denotes the first input observation.
            values = window[
                feature_columns
            ].to_numpy(dtype=np.float32)

            sequences.append(values)

            targets.append(
                float(target["ndvi_mean"])
            )

            metadata.append({
                "split": split,
                "field_id": field_id,
                "season": season,
                "start_date": (
                    window["date"].iloc[0]
                    .date().isoformat()
                ),
                "end_date": (
                    last_date.date().isoformat()
                ),
                "target_date": (
                    target["date"].date().isoformat()
                ),
                "forecast_days": forecast_gap,
                "window_duration_days": (
                    last_date
                    - window["date"].iloc[0]
                ).days,
                "last_ndvi": float(
                    window["ndvi_mean"].iloc[-1]
                ),
                "target_ndvi": float(
                    target["ndvi_mean"]
                ),
            })

    if not sequences:
        raise ValueError(
            f"No sequences created for {split}"
        )

    return (
        np.stack(sequences),
        np.asarray(targets, dtype=np.float32),
        pd.DataFrame(metadata),
    )


def main():

    parser = argparse.ArgumentParser(
        description="Prepare LSTM growth trajectory sequences."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to the vegetation-index CSV.",
    )

    parser.add_argument(
        "--source-type",
        default=None,
        help="Expected declared satellite source type.",
    )

    parser.add_argument(
        "--feature-profile",
        choices=list(FEATURE_PROFILES),
        default="full",
        help=(
            "full: NDVI, NDRE, SI and temporal features; "
            "ndvi-only: NDVI and temporal features."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New directory for separate experimental outputs.",
    )

    parser.add_argument(
        "--split-policy",
        choices=["original", "shared"],
        default="original",
        help="Use the original benchmark split or Rehan's shared season split.",
    )

    args = parser.parse_args()

    season_splits = (
        SHARED_SEASON_SPLITS
        if args.split_policy == "shared"
        else SEASON_SPLITS
    )

    if args.split_policy == "shared" and args.input is None:
        parser.error("Shared split requires --input with integrated partition metadata.")

    input_file = (
        args.input.resolve()
        if args.input is not None
        else INPUT_FILE
    )

    source_type = (
        args.source_type
        if args.source_type is not None
        else NATIVE_SOURCE_TYPE
    )

    feature_profile = args.feature_profile

    vegetation_features = FEATURE_PROFILES[
        feature_profile
    ]

    feature_columns = [
        *vegetation_features,
        *TEMPORAL_FEATURES,
    ]

    # Protect the original baseline.
    if (
        args.input is not None
        or args.source_type is not None
        or feature_profile != "full"
        or args.split_policy != "original"
    ) and args.output_dir is None:

        parser.error(
            "Custom inputs require --output-dir "
            "to protect the existing baseline."
        )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else None
    )

    if output_dir is not None:

        if output_dir.exists():
            parser.error(
                f"Experimental output directory already exists: "
                f"{output_dir}"
            )

        output_file = (
            output_dir / "growth_sequences.pt"
        )

        metadata_file = (
            output_dir / "growth_sequences_metadata.csv"
        )

    else:

        output_file = OUTPUT_FILE
        metadata_file = METADATA_FILE

    df = load_observations(
        input_file=input_file,
        expected_source_type=source_type,
        vegetation_features=vegetation_features,
        season_splits=season_splits,
        require_shared_metadata=(args.split_policy == "shared"),
    )

    datasets = {}
    metadata_parts = []

    for split in season_splits:

        x, y, meta = create_sequences(
            df,
            split,
            feature_columns=feature_columns,
            season_splits=season_splits,
        )

        datasets[split] = {
            "X": x,
            "y": y,
        }

        metadata_parts.append(meta)

    # Fit normalization on training inputs only.
    train_x = datasets["train"]["X"]

    flat_train = train_x.reshape(
        -1, len(feature_columns)
    ).astype(np.float64)

    means = flat_train.mean(axis=0)
    stds = flat_train.std(axis=0)

    stds = np.where(
        stds < 1e-8, 1.0, stds
    )

    for split, data in datasets.items():

        x = (data["X"] - means) / stds

        if not np.isfinite(x).all():
            raise ValueError(
                f"Invalid normalized inputs: {split}"
            )

        if not np.isfinite(data["y"]).all():
            raise ValueError(
                f"Invalid targets: {split}"
            )

        data["X"] = torch.tensor(
            x, dtype=torch.float32
        )

        # Keep targets in original NDVI units.
        data["y"] = torch.tensor(
            data["y"], dtype=torch.float32
        )

    metadata = pd.concat(
        metadata_parts,
        ignore_index=True,
    )

    if (
        metadata.groupby("season")["split"]
        .nunique().max() != 1
    ):
        raise ValueError("Season leakage detected.")

    # Create a new experiment directory only after
    # successful sequence preparation.
    if output_dir is not None:

        output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

    metadata.to_csv(
        metadata_file, index=False
    )

    torch.save(
        {
            "datasets": datasets,
            "feature_profile": feature_profile,
            "feature_columns": feature_columns,
            "sequence_length": SEQUENCE_LENGTH,
            "forecast_days": FORECAST_DAYS,
            "normalization_mean": means.tolist(),
            "normalization_std": stds.tolist(),
            "normalization_fitted_on": "train",
            "season_splits": season_splits,
            "target": "next_weekly_ndvi",
            "source": str(input_file),
            "source_type": source_type,
            "data_type": (
                "Exploratory vegetation-index forecasting; "
                "not measured yield or validated wheat growth"
            ),
        },
        output_file,
    )

    print("\nGROWTH SEQUENCE PREPARATION: PASS")

    print("Input dataset:", input_file)
    print("Declared source type:", source_type)
    print("Feature profile:", feature_profile)
    print("Split policy:", args.split_policy)
    print("Accepted observations:", len(df))
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Input features:", feature_columns)
    print("Number of input features:", len(feature_columns))
    print("Forecast horizon:", FORECAST_DAYS)
    print("Normalization fitted on: train only")

    for split, data in datasets.items():

        print("\nSPLIT:", split)
        print("X shape:", tuple(data["X"].shape))
        print("y shape:", tuple(data["y"].shape))

        print(
            "Seasons:",
            sorted(
                metadata.loc[
                    metadata["split"] == split,
                    "season"
                ].unique()
            )
        )

        print(
            "Target NDVI range:",
            float(data["y"].min()),
            float(data["y"].max()),
        )

    print("\nSEQUENCES PER SEASON:")

    print(
        metadata.groupby(
            ["split", "season"]
        ).size().to_string()
    )

    print("\nINPUT WINDOW DURATION:")

    print(
        metadata["window_duration_days"]
        .describe().to_string()
    )

    print("\nTotal sequences:", len(metadata))
    print("Saved tensor:", output_file)
    print("Saved metadata:", metadata_file)


if __name__ == "__main__":
    main()
