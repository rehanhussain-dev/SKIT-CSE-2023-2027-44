
"""
Prepare experimental historical WOFOST-LSTM fusion datasets.

Potential and water-limited scenarios remain separate.

Simulated physical targets are NOT verified field measurements.
No test tensors are exported for training.
"""

import hashlib
from pathlib import Path

import torch

from .fusion_alignment import (
    align_sequences,
    read_rows,
    PHYSICAL_COLUMNS,
)

from .physics_loss import PHYSICAL_FEATURES


ROOT = Path(__file__).resolve().parent.parent

EXPERIMENT_DIR = (
    ROOT / "lstm" / "experiments" / "shared_split"
)

NATIVE_DIR = EXPERIMENT_DIR / "native_full"

SATELLITE_FILE = (
    EXPERIMENT_DIR / "integrated_field_timeseries.csv"
)

SEQUENCE_FILE = (
    NATIVE_DIR / "growth_sequences.pt"
)

METADATA_FILE = (
    NATIVE_DIR / "growth_sequences_metadata.csv"
)

SCENARIO_DIR = (
    ROOT / "wofost" / "outputs" / "historical_scenarios"
)

SUMMARY_FILE = (
    SCENARIO_DIR / "historical_scenario_summary.csv"
)

WEATHER_FILE = (
    ROOT / "wofost" / "weather" / "processed"
    / "nasa_power_historical_2016_2024.csv"
)

OUTPUT_DIR = EXPERIMENT_DIR / "fusion_datasets"

MODES = ("potential", "water_limited")

SPLITS = ("train", "validation")

FIELD_ID = "farmA"

EXPECTED_SPLITS = {
    "train": [
        f"{year}-{year + 1}"
        for year in range(2016, 2023)
    ],
    "validation": ["2023-2024"],
    "test": ["2024-2025", "2025-2026"],
}


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_satellite_dataset():

    data = torch.load(
        SEQUENCE_FILE,
        map_location="cpu",
        weights_only=True,
    )

    require(
        data["season_splits"] == EXPECTED_SPLITS,
        "Unexpected seasonal partitions.",
    )

    require(
        data["normalization_fitted_on"] == "train",
        "Normalization must use training data only.",
    )

    require(
        data["sequence_length"] == 4,
        "Unexpected sequence length.",
    )

    require(
        data["forecast_days"] == 7,
        "Unexpected forecast horizon.",
    )

    require(
        data["feature_columns"] == [
            "ndvi_mean",
            "ndre_mean",
            "si_mean",
            "days_since_season_start",
            "days_since_previous_observation",
        ],
        "Unexpected satellite feature configuration.",
    )

    require(
        Path(data["source"]).resolve()
        == SATELLITE_FILE.resolve(),
        "Satellite source mismatch.",
    )

    require(
        tuple(PHYSICAL_COLUMNS)
        == tuple(PHYSICAL_FEATURES),
        "Physical feature order mismatch.",
    )

    return data


def load_scenario_manifest():

    rows = read_rows(SUMMARY_FILE)

    weather_hash = sha256(WEATHER_FILE)

    manifest = {}

    for row in rows:

        season = row["season"]
        mode = row["production_mode"]
        split = row["split"]

        require(
            split in SPLITS,
            "Test scenario is not permitted.",
        )

        require(
            season in EXPECTED_SPLITS[split],
            "Incorrect scenario partition.",
        )

        require(
            mode in MODES,
            "Unknown production mode.",
        )

        require(
            row["field_id"] == FIELD_ID,
            "Unexpected field association.",
        )

        require(
            row["data_status"]
            == "experimental_simulation",
            "Unexpected physical source status.",
        )

        require(
            row["verified_field_target"].lower()
            == "false",
            "Scenario cannot be a verified field target.",
        )

        require(
            row["crop_identity_status"] == "unverified",
            "Unexpected crop identity status.",
        )

        require(
            row["management_status"] == "hypothetical",
            "Unexpected management status.",
        )

        require(
            row["weather_sha256"] == weather_hash,
            "Weather provenance mismatch.",
        )

        filename = f"wheat_{season}_{mode}_daily.csv"

        require(
            row["trajectory_file"] == filename,
            "Unexpected trajectory filename.",
        )

        path = SCENARIO_DIR / filename

        require(
            path.is_file(),
            f"Missing trajectory: {path}",
        )

        key = (season, mode)

        require(
            key not in manifest,
            f"Duplicate scenario: {key}",
        )

        manifest[key] = {
            **row,
            "path": path,
            "sha256": sha256(path),
        }

    expected = {
        (season, mode)
        for split in SPLITS
        for season in EXPECTED_SPLITS[split]
        for mode in MODES
    }

    require(
        set(manifest) == expected,
        "Incomplete historical scenario manifest.",
    )

    return manifest


def build_alignment(manifest, mode):

    alignment = {}

    for (season, scenario_mode), item in manifest.items():

        if scenario_mode != mode:
            continue

        records = align_sequences(
            METADATA_FILE,
            SATELLITE_FILE,
            item["path"],
            field_id=FIELD_ID,
            season=season,
        )

        for record in records:

            if record["season"] != season:
                continue

            require(
                record["split"] == item["split"],
                "Alignment partition mismatch.",
            )

            require(
                record["field_id"] == FIELD_ID,
                "Alignment field mismatch.",
            )

            key = (
                record["field_id"],
                record["season"],
                record["input_dates"][0],
                record["input_dates"][-1],
                record["target_date"],
            )

            require(
                key not in alignment,
                "Duplicate aligned sequence.",
            )

            alignment[key] = record

    return alignment


def prepare_partition(
    data,
    metadata,
    alignment,
    split,
):

    satellite = data["datasets"][split]["X"]

    ndvi_target = data["datasets"][split]["y"]

    rows = [
        row for row in metadata
        if row["split"] == split
    ]

    count = len(rows)

    require(
        satellite.shape == (count, 4, 5),
        f"Invalid satellite shape: {split}",
    )

    require(
        ndvi_target.shape == (count,),
        f"Invalid NDVI target shape: {split}",
    )

    require(
        torch.isfinite(satellite).all(),
        "Invalid satellite inputs.",
    )

    # Check target alignment with sequence metadata.
    expected_targets = torch.tensor(
        [float(row["target_ndvi"]) for row in rows],
        dtype=ndvi_target.dtype,
    )

    require(
        torch.allclose(
            ndvi_target,
            expected_targets,
            atol=1e-8,
            rtol=0,
        ),
        "Satellite target metadata mismatch.",
    )

    # Missing physical values remain NaN.
    # The existing model safely masks these values.
    physical = torch.full(
        (count, 4, 5),
        float("nan"),
        dtype=torch.float32,
    )

    physical_mask = torch.zeros(
        (count, 4),
        dtype=torch.bool,
    )

    physical_target = torch.full(
        (count, 5),
        float("nan"),
        dtype=torch.float32,
    )

    simulated_target_mask = torch.zeros(
        count,
        dtype=torch.bool,
    )

    verified_target_mask = torch.zeros(
        count,
        dtype=torch.bool,
    )

    sequence_metadata = []

    for index, row in enumerate(rows):

        key = (
            row["field_id"],
            row["season"],
            row["start_date"],
            row["end_date"],
            row["target_date"],
        )

        require(
            key in alignment,
            f"Missing sequence alignment: {key}",
        )

        record = alignment[key]

        require(
            record["split"] == split,
            "Sequence partition mismatch.",
        )

        require(
            all(
                day < record["target_date"]
                for day in record["input_dates"]
            ),
            "Future information in physical inputs.",
        )

        for step, values in enumerate(
            record["physical_inputs"]
        ):

            if values is None:
                continue

            physical[index, step] = torch.tensor(
                values,
                dtype=torch.float32,
            )

            physical_mask[index, step] = True

        target = record["physical_target"]

        if target is not None:

            physical_target[index] = torch.tensor(
                target,
                dtype=torch.float32,
            )

            # Eligible ONLY for experimental
            # simulation-based supervision.
            simulated_target_mask[index] = True

        sequence_metadata.append({
            **row,
            "input_dates": list(
                record["input_dates"]
            ),
            "physical_input_mask": list(
                record["physical_mask"]
            ),
            "simulated_target_available":
                target is not None,
            "verified_target_available": False,
        })

    require(
        torch.isfinite(
            physical[physical_mask]
        ).all(),
        "Non-finite available physical inputs.",
    )

    require(
        torch.isfinite(
            physical_target[simulated_target_mask]
        ).all(),
        "Non-finite simulated physical targets.",
    )

    require(
        (
            physical_target[simulated_target_mask]
            >= 0
        ).all(),
        "Negative simulated physical targets.",
    )

    require(
        torch.isnan(
            physical[~physical_mask]
        ).all(),
        "Invalid missing-input representation.",
    )

    fully_matched = (
        physical_mask.all(dim=1)
        & simulated_target_mask
    )

    print(
        split,
        "| Satellite sequences:", count,
        "| All physical inputs:",
        int(physical_mask.all(dim=1).sum()),
        "| Simulated targets:",
        int(simulated_target_mask.sum()),
        "| Fully matched:",
        int(fully_matched.sum()),
        "| Verified targets:",
        int(verified_target_mask.sum()),
    )

    return {
        "satellite": satellite,
        "ndvi_target": ndvi_target,
        "physical": physical,
        "physical_mask": physical_mask,
        "physical_target": physical_target,
        "simulated_target_mask": simulated_target_mask,
        "verified_target_mask": verified_target_mask,
        "fully_matched": fully_matched,
        "metadata": sequence_metadata,
    }


def main():

    require(
        not OUTPUT_DIR.exists(),
        f"Output directory already exists: {OUTPUT_DIR}",
    )

    data = load_satellite_dataset()

    metadata = read_rows(METADATA_FILE)

    manifest = load_scenario_manifest()

    outputs = {}

    for mode in MODES:

        print("\nPRODUCTION MODE:", mode)

        alignment = build_alignment(
            manifest,
            mode,
        )

        partitions = {}

        for split in SPLITS:

            partitions[split] = prepare_partition(
                data,
                metadata,
                alignment,
                split,
            )

        outputs[mode] = {
            "datasets": partitions,
            "production_mode": mode,
            "satellite_features":
                data["feature_columns"],
            "physical_features":
                list(PHYSICAL_FEATURES),
            "sequence_length": 4,
            "forecast_days": 7,
            "normalization_fitted_on": "train",
            "normalization_mean":
                data["normalization_mean"],
            "normalization_std":
                data["normalization_std"],
            "season_splits": {
                split: EXPECTED_SPLITS[split]
                for split in SPLITS
            },
            "satellite_tensor_sha256":
                sha256(SEQUENCE_FILE),
            "satellite_csv_sha256":
                sha256(SATELLITE_FILE),
            "metadata_sha256":
                sha256(METADATA_FILE),
            "scenario_manifest_sha256":
                sha256(SUMMARY_FILE),
            "weather_sha256":
                sha256(WEATHER_FILE),
            "trajectory_sha256": {
                season: item["sha256"]
                for (season, scenario_mode), item
                in manifest.items()
                if scenario_mode == mode
            },
            "physical_source":
                "hypothetical WOFOST simulation",
            "crop_identity_status": "unverified",
            "management_status": "hypothetical",
            "biological_calibration": "pending",
            "verified_field_targets": False,
            "test_exported": False,
            "data_status":
                "experimental_fusion_only",
        }

    # Save only after both production modes pass.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    for mode, output in outputs.items():

        path = OUTPUT_DIR / f"fusion_{mode}.pt"

        with path.open("xb") as file:
            torch.save(output, file)

        print("\nSaved:", path)

    print("\nFUSION DATASET PREPARATION: PASS")
    print("Production modes exported: 2")
    print("Test tensors exported: NO")
    print("Verified field targets: 0")
    print("Biological calibration: PENDING")


if __name__ == "__main__":
    main()
