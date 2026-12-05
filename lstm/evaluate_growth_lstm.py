
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lstm_model import YieldLSTM


BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "growth_sequences.pt"

CHECKPOINT_FILE = (
    BASE_DIR / "outputs" / "growth_lstm_best.pt"
)

METADATA_FILE = (
    BASE_DIR / "growth_sequences_metadata.csv"
)

NATIVE_SOURCE_TYPE = "Sentinel-2 nominal 10m export"

RIDGE_ALPHA = 1.0


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    if actual.shape != predicted.shape:
        raise ValueError("Prediction shape mismatch.")

    if actual.size == 0:
        raise ValueError("Empty evaluation dataset.")

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError("Non-finite evaluation values.")

    error = predicted - actual

    mse = np.mean(error ** 2)

    ss_tot = np.sum(
        (actual - actual.mean()) ** 2
    )

    return {
        "MAE": np.mean(np.abs(error)),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": (
            1 - np.sum(error ** 2) / ss_tot
            if ss_tot > 0
            else np.nan
        ),
        "Bias": np.mean(error),
    }


def ridge_predict(train_x, train_y, eval_x):

    x = train_x.reshape(
        len(train_x), -1
    ).astype(np.float64)

    z = eval_x.reshape(
        len(eval_x), -1
    ).astype(np.float64)

    y = train_y.astype(np.float64)

    x_mean = x.mean(axis=0)
    y_mean = y.mean()

    xc = x - x_mean
    yc = y - y_mean

    coefficients = np.linalg.solve(
        xc.T @ xc
        + RIDGE_ALPHA * np.eye(x.shape[1]),
        xc.T @ yc,
    )

    intercept = y_mean - x_mean @ coefficients

    return z @ coefficients + intercept


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the LSTM growth forecasting model."
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to the prepared growth sequence tensor.",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to the trained LSTM checkpoint.",
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional path to the sequence metadata CSV.",
    )

    args = parser.parse_args()

    split = args.split

    custom_experiment = any(
        value is not None
        for value in [
            args.data,
            args.checkpoint,
            args.metadata,
        ]
    )

    # Require matching experimental inputs.
    # Do not accidentally evaluate a custom dataset
    # using the original baseline checkpoint.
    if custom_experiment and (
        args.data is None
        or args.checkpoint is None
    ):

        parser.error(
            "Custom evaluation requires both "
            "--data and --checkpoint."
        )

    data_file = (
        args.data.resolve()
        if args.data is not None
        else DATA_FILE
    )

    checkpoint_file = (
        args.checkpoint.resolve()
        if args.checkpoint is not None
        else CHECKPOINT_FILE
    )

    if args.metadata is not None:

        metadata_file = args.metadata.resolve()

    elif custom_experiment:

        metadata_file = (
            data_file.parent
            / "growth_sequences_metadata.csv"
        )

    else:

        metadata_file = METADATA_FILE

    # Verify all required input files.
    for file_path in [
        data_file,
        checkpoint_file,
        metadata_file,
    ]:

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

    torch.set_num_threads(1)

    # Read the exact dataset bytes used for evaluation.
    dataset_bytes = data_file.read_bytes()

    dataset_sha256 = hashlib.sha256(
        dataset_bytes
    ).hexdigest()

    data = torch.load(
        io.BytesIO(dataset_bytes),
        map_location="cpu",
        weights_only=True,
    )

    del dataset_bytes

    checkpoint = torch.load(
        checkpoint_file,
        map_location="cpu",
        weights_only=True,
    )

    # Verify the dataset fingerprint recorded
    # during training.
    saved_sha256 = checkpoint.get(
        "dataset_sha256"
    )

    if saved_sha256 is not None:

        if saved_sha256 != dataset_sha256:

            raise ValueError(
                "Dataset fingerprint mismatch. "
                "The checkpoint was trained using "
                "a different sequence tensor."
            )

        print("Dataset fingerprint: PASS")

    elif custom_experiment:

        raise ValueError(
            "Custom checkpoint is missing dataset_sha256. "
            "Use the updated training script."
        )

    else:

        print(
            "Dataset fingerprint: NOT AVAILABLE "
            "(legacy baseline checkpoint)"
        )

    # Validate checkpoint compatibility.
    for key in [
        "feature_columns",
        "sequence_length",
        "forecast_days",
        "normalization_mean",
        "normalization_std",
        "normalization_fitted_on",
        "season_splits",
        "target",
    ]:

        if data[key] != checkpoint[key]:

            raise ValueError(
                f"Checkpoint mismatch: {key}"
            )

    if data["target"] != "next_weekly_ndvi":

        raise ValueError(
            "Unexpected target."
        )

    if data["normalization_fitted_on"] != "train":

        raise ValueError(
            "Invalid normalization."
        )

    # Validate satellite source provenance.
    source_type = data.get("source_type")

    if source_type is None:

        if data_file.resolve() != DATA_FILE.resolve():

            raise ValueError(
                "Custom dataset is missing source_type."
            )

        source_type = NATIVE_SOURCE_TYPE

    if (
        not isinstance(source_type, str)
        or not source_type.strip()
    ):

        raise ValueError(
            "Invalid dataset source type."
        )

    checkpoint_source_type = checkpoint.get(
        "source_type"
    )

    if checkpoint_source_type is not None:

        if checkpoint_source_type != source_type:

            raise ValueError(
                "Checkpoint source type mismatch."
            )

    elif custom_experiment or saved_sha256 is not None:

        raise ValueError(
            "Checkpoint is missing source_type."
        )

    source_file = data.get("source")

    if (
        not isinstance(source_file, str)
        or not source_file.strip()
    ):

        raise ValueError(
            "Missing dataset source provenance."
        )

    checkpoint_source = checkpoint.get("source")

    if checkpoint_source is not None:

        if checkpoint_source != source_file:

            raise ValueError(
                "Checkpoint observation source mismatch."
            )

    elif custom_experiment or saved_sha256 is not None:

        raise ValueError(
            "Checkpoint is missing source provenance."
        )

    print(
        "Checkpoint configuration compatibility: PASS"
    )

    if checkpoint_source_type is not None:

        print("Source provenance compatibility: PASS")

    else:

        print(
            "Source provenance compatibility: "
            "LEGACY BASELINE"
        )

    train_x = data["datasets"]["train"]["X"]
    train_y = data["datasets"]["train"]["y"]

    eval_x = data["datasets"][split]["X"]
    eval_y = data["datasets"][split]["y"]

    input_size = len(data["feature_columns"])

    # Validate evaluation and training data shapes.
    for name, x, y in [
        ("train", train_x, train_y),
        (split, eval_x, eval_y),
    ]:

        if (
            x.ndim != 3
            or x.shape[1] != data["sequence_length"]
            or x.shape[2] != input_size
            or y.shape != (len(x),)
            or len(x) == 0
        ):

            raise ValueError(
                f"Invalid dataset shape: {name}"
            )

        if not (
            torch.isfinite(x).all()
            and torch.isfinite(y).all()
        ):

            raise ValueError(
                f"Invalid dataset values: {name}"
            )

    actual = eval_y.numpy()

    metadata = pd.read_csv(
        metadata_file
    )

    required_columns = [
        "split",
        "field_id",
        "season",
        "target_ndvi",
        "last_ndvi",
    ]

    missing = [
        col for col in required_columns
        if col not in metadata.columns
    ]

    if missing:

        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    metadata = metadata[
        metadata["split"] == split
    ].reset_index(drop=True)

    if len(metadata) != len(actual):

        raise ValueError(
            "Metadata count mismatch."
        )

    if metadata[required_columns].isna().any().any():

        raise ValueError(
            "Missing evaluation metadata values."
        )

    if not set(metadata["season"]).issubset(
        set(data["season_splits"][split])
    ):

        raise ValueError(
            "Metadata season split mismatch."
        )

    if not np.allclose(
        actual,
        metadata["target_ndvi"].to_numpy(),
    ):

        raise ValueError(
            "Metadata target mismatch."
        )

    # 1. Persistence baseline.
    idx = data["feature_columns"].index(
        "ndvi_mean"
    )

    persistence = (
        eval_x[:, -1, idx].numpy()
        * data["normalization_std"][idx]
        + data["normalization_mean"][idx]
    )

    if not np.allclose(
        persistence,
        metadata["last_ndvi"].to_numpy(),
    ):

        raise ValueError(
            "Last NDVI mismatch."
        )

    print("Sequence metadata consistency: PASS")

    # 2. Ridge regression baseline.
    ridge = ridge_predict(
        train_x.numpy(),
        train_y.numpy(),
        eval_x.numpy(),
    )

    # 3. Trained LSTM.
    model = YieldLSTM(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():

        lstm = (
            model(eval_x)
            .squeeze(-1)
            .numpy()
        )

    predictions = {
        "Persistence": persistence,
        "Ridge": ridge,
        "LSTM": lstm,
    }

    results = pd.DataFrame([
        {
            "Model": name,
            **calculate_metrics(actual, values),
        }
        for name, values in predictions.items()
    ]).sort_values("RMSE")

    # Verify saved checkpoint performance.
    if split == "validation":

        restored_mse = calculate_metrics(
            actual, lstm
        )["MSE"]

        if not np.isclose(
            restored_mse,
            checkpoint["best_validation_mse"],
            rtol=1e-5,
            atol=1e-8,
        ):

            raise ValueError(
                "Checkpoint validation MSE mismatch."
            )

        print("Checkpoint reproduction: PASS")

    print("\nGROWTH MODEL EVALUATION")
    print("-----------------------")

    print("Input tensor:", data_file)
    print("Model checkpoint:", checkpoint_file)
    print("Sequence metadata:", metadata_file)
    print("Observation source:", source_file)
    print("Declared source type:", source_type)
    print("Dataset SHA-256:", dataset_sha256)

    print("Split:", split)
    print("Samples:", len(actual))
    print("Checkpoint epoch:", checkpoint["best_epoch"])
    print("Ridge alpha:", RIDGE_ALPHA)

    print("\nOVERALL MODEL COMPARISON:")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    print("\nSEASON-WISE PERFORMANCE:")

    for season, group in metadata.groupby("season"):

        indices = group.index.to_numpy()

        season_results = pd.DataFrame([
            {
                "Model": name,
                **calculate_metrics(
                    actual[indices],
                    values[indices],
                ),
            }
            for name, values in predictions.items()
        ])

        print("\nSeason:", season)
        print("Samples:", len(indices))

        print(
            season_results.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    print("\nNDVI RANGE CHECK:")

    for name, values in predictions.items():

        outside = np.sum(
            (values < -1) | (values > 1)
        )

        print(
            name,
            "| Outside [-1, 1]:",
            int(outside),
        )

    print(
        "\nLowest RMSE model:",
        results.iloc[0]["Model"],
    )

    print("Additional output files created: NONE")
    print("\nMODEL EVALUATION: PASS")


if __name__ == "__main__":
    main()
