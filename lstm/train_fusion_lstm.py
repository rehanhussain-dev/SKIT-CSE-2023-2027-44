
"""
Experimental historical WOFOST-LSTM joint training.

Physical supervision comes from hypothetical simulations,
not verified field observations or measured crop yields.

Training and validation only. No test evaluation.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch

from .fusion_model import PhysicsFusionLSTM
from .fusion_loss import FusionTrainingLoss
from .physics_loss import PHYSICAL_FEATURES


ROOT = Path(__file__).resolve().parent.parent

EXPERIMENT_DIR = (
    ROOT / "lstm" / "experiments" / "shared_split"
)

DATA_DIR = EXPERIMENT_DIR / "fusion_datasets"

SEED = 42
LEARNING_RATE = 0.001
MAX_EPOCHS = 200
PATIENCE = 20
MIN_DELTA = 1e-8


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def require(condition, message):

    if not condition:
        raise ValueError(message)


def validate_dataset(data, mode):

    require(
        set(data["datasets"])
        == {"train", "validation"},
        "Only training and validation are permitted.",
    )

    require(
        data["production_mode"] == mode,
        "Production mode mismatch.",
    )

    require(
        data["data_status"]
        == "experimental_fusion_only",
        "Unexpected dataset status.",
    )

    require(
        not data["verified_field_targets"],
        "Unexpected verified field target declaration.",
    )

    require(
        not data["test_exported"],
        "Test data is not permitted.",
    )

    require(
        data["normalization_fitted_on"] == "train",
        "Normalization provenance mismatch.",
    )

    require(
        tuple(data["physical_features"])
        == tuple(PHYSICAL_FEATURES),
        "Physical feature order mismatch.",
    )

    require(
        len(data["satellite_features"]) == 5,
        "Unexpected satellite features.",
    )

    require(
        data["sequence_length"] == 4
        and data["forecast_days"] == 7,
        "Unexpected temporal configuration.",
    )

    observed_seasons = {}

    for split, partition in data["datasets"].items():

        count = len(partition["ndvi_target"])

        require(
            count > 0,
            f"Empty partition: {split}",
        )

        require(
            partition["satellite"].shape
            == (count, 4, 5),
            "Invalid satellite tensor shape.",
        )

        require(
            partition["physical"].shape
            == (count, 4, 5),
            "Invalid physical tensor shape.",
        )

        require(
            partition["physical_mask"].shape
            == (count, 4),
            "Invalid physical mask shape.",
        )

        require(
            partition["physical_target"].shape
            == (count, 5),
            "Invalid physical target shape.",
        )

        mask = partition["simulated_target_mask"]

        require(
            mask.dtype == torch.bool
            and mask.shape == (count,),
            "Invalid simulated target mask.",
        )

        require(
            mask.any(),
            "No simulated physical supervision.",
        )

        require(
            not partition["verified_target_mask"].any(),
            "Verified field targets are unavailable.",
        )

        require(
            len(partition["metadata"]) == count,
            "Metadata length mismatch.",
        )

        for row in partition["metadata"]:

            require(
                row["split"] == split,
                "Metadata partition mismatch.",
            )

            season = row["season"]

            require(
                season in data["season_splits"][split],
                "Unexpected season in partition.",
            )

            require(
                observed_seasons.setdefault(
                    season, split
                ) == split,
                "Season leakage detected.",
            )

            require(
                all(
                    day < row["target_date"]
                    for day in row["input_dates"]
                ),
                "Future information in model inputs.",
            )


def forward_loss(model, criterion, partition):

    predictions = model(
        partition["satellite"],
        partition["physical"],
        partition["physical_mask"],
    )

    losses = criterion(
        predictions,
        partition["ndvi_target"],
        partition["physical_target"],
        partition["simulated_target_mask"],
    )

    return predictions, losses


def evaluate(model, criterion, partition):

    model.eval()

    with torch.no_grad():

        predictions, losses = forward_loss(
            model,
            criterion,
            partition,
        )

        error = (
            predictions["ndvi"]
            - partition["ndvi_target"]
        )

        mask = partition["simulated_target_mask"]

        predicted_physical = (
            predictions["physical"][mask]
        )

        target_physical = (
            partition["physical_target"][mask]
        )

        balance = (
            predicted_physical[:, 1]
            - predicted_physical[:, 2]
            - predicted_physical[:, 3]
            - predicted_physical[:, 4]
        )

        metrics = {
            "total_loss":
                losses["total_loss"].item(),

            "ndvi_mse":
                losses["ndvi_loss"].item(),

            "ndvi_mae":
                error.abs().mean().item(),

            "ndvi_rmse":
                error.square().mean().sqrt().item(),

            "ndvi_bias":
                error.mean().item(),

            "physical_target_loss":
                losses["physical_target_loss"].item(),

            "physics_loss":
                losses["physics_loss"].item(),

            "nonnegative_loss":
                losses["nonnegative_loss"].item(),

            "biomass_balance_loss":
                losses["biomass_balance_loss"].item(),

            "storage_consistency_loss":
                losses["storage_consistency_loss"].item(),

            "balance_mae_kg_ha":
                balance.abs().mean().item(),

            "negative_physical_values":
                int(
                    (predicted_physical < 0)
                    .sum().item()
                ),

            "storage_violations":
                int(
                    (
                        predicted_physical[:, 4]
                        > predicted_physical[:, 1]
                    ).sum().item()
                ),

            "simulated_targets":
                int(mask.sum().item()),
        }

        physical_mae = (
            predicted_physical
            - target_physical
        ).abs().mean(dim=0)

        for name, value in zip(
            PHYSICAL_FEATURES,
            physical_mae.tolist(),
        ):

            metrics[f"simulated_{name}_mae"] = value

        require(
            all(
                math.isfinite(value)
                for value in metrics.values()
            ),
            "Non-finite evaluation metrics.",
        )

        return metrics


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train experimental WOFOST-LSTM fusion."
        )
    )

    parser.add_argument(
        "--mode",
        choices=["potential", "water_limited"],
        required=True,
    )

    parser.add_argument(
        "--physical-weight",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--physics-weight",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    for value in (
        args.physical_weight,
        args.physics_weight,
    ):

        require(
            math.isfinite(value) and value >= 0,
            "Loss weights must be finite and nonnegative.",
        )

    output_dir = args.output_dir.resolve()

    require(
        not output_dir.exists(),
        f"Output directory already exists: {output_dir}",
    )

    data_file = (
        DATA_DIR / f"fusion_{args.mode}.pt"
    )

    dataset_hash = sha256(data_file)

    data = torch.load(
        data_file,
        map_location="cpu",
        weights_only=True,
    )

    validate_dataset(data, args.mode)

    train = data["datasets"]["train"]
    validation = data["datasets"]["validation"]

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    model_config = {
        "satellite_input_size": 5,
        "satellite_hidden_size": 16,
        "physical_hidden_size": 16,
        "fusion_hidden_size": 16,
    }

    model = PhysicsFusionLSTM(
        **model_config
    )

    criterion = FusionTrainingLoss(
        physical_target_weight=args.physical_weight,
        physics_weight=args.physics_weight,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print("EXPERIMENTAL FUSION LSTM TRAINING")
    print("-" * 55)
    print("Production mode:", args.mode)
    print("Dataset:", data_file)
    print("Dataset SHA-256:", dataset_hash)
    print("Random seed:", SEED)
    print("Device: CPU")
    print("Training samples:", len(train["ndvi_target"]))
    print(
        "Validation samples:",
        len(validation["ndvi_target"]),
    )

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    print("Physical weight:", args.physical_weight)
    print("Physics weight:", args.physics_weight)
    print("Training method: full batch")
    print("Checkpoint criterion: validation NDVI MSE")
    print("Physical supervision: SIMULATED ONLY")

    initial = evaluate(
        model,
        criterion,
        validation,
    )

    print(
        "Initial validation NDVI MSE:",
        initial["ndvi_mse"],
    )

    best_score = float("inf")
    best_epoch = None
    best_state = None

    history = []
    stale_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        optimizer.zero_grad(set_to_none=True)

        _, losses = forward_loss(
            model,
            criterion,
            train,
        )

        total_loss = losses["total_loss"]

        require(
            torch.isfinite(total_loss),
            "Non-finite training loss.",
        )

        total_loss.backward()

        require(
            all(
                p.grad is not None
                and torch.isfinite(p.grad).all()
                for p in model.parameters()
            ),
            "Missing or invalid model gradients.",
        )

        optimizer.step()

        train_metrics = evaluate(
            model,
            criterion,
            train,
        )

        val_metrics = evaluate(
            model,
            criterion,
            validation,
        )

        history.append({
            "epoch": epoch,

            **{
                f"train_{k}": v
                for k, v in train_metrics.items()
            },

            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            },
        })

        score = val_metrics["ndvi_mse"]

        if score < best_score - MIN_DELTA:

            best_score = score
            best_epoch = epoch

            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor
                in model.state_dict().items()
            }

            stale_epochs = 0

        else:

            stale_epochs += 1

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Train total: "
                f"{train_metrics['total_loss']:.8f} | "
                f"Val NDVI MSE: "
                f"{score:.8f} | "
                f"Val physical: "
                f"{val_metrics['physical_target_loss']:.6f} | "
                f"Val physics: "
                f"{val_metrics['physics_loss']:.6f}"
            )

        if stale_epochs >= PATIENCE:

            print("Early stopping at epoch", epoch)
            break

    require(
        best_state is not None,
        "No valid model checkpoint.",
    )

    model.load_state_dict(best_state)

    final_train = evaluate(
        model,
        criterion,
        train,
    )

    final_validation = evaluate(
        model,
        criterion,
        validation,
    )

    require(
        math.isclose(
            final_validation["ndvi_mse"],
            best_score,
            abs_tol=1e-8,
            rel_tol=1e-6,
        ),
        "Checkpoint reproduction failed.",
    )

    require(
        sha256(data_file) == dataset_hash,
        "Dataset changed during training.",
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    checkpoint_file = (
        output_dir / "fusion_lstm_best.pt"
    )

    checkpoint = {
        "model_state_dict": best_state,
        "model_config": model_config,
        "production_mode": args.mode,
        "dataset_sha256": dataset_hash,
        "dataset_path": str(data_file),
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "training_method": "full_batch",
        "physical_target_weight":
            args.physical_weight,
        "physics_weight": args.physics_weight,
        "best_epoch": best_epoch,
        "checkpoint_criterion":
            "validation_ndvi_mse",
        "satellite_features":
            data["satellite_features"],
        "physical_features":
            data["physical_features"],
        "season_splits": data["season_splits"],
        "initial_validation_metrics": initial,
        "training_metrics": final_train,
        "validation_metrics": final_validation,
        "data_status":
            "experimental_simulation_based_fusion",
        "biological_calibration": "pending",
        "verified_field_targets": False,
        "test_evaluated": False,
    }

    with checkpoint_file.open("xb") as file:

        torch.save(checkpoint, file)

    history_file = (
        output_dir / "fusion_training_history.csv"
    )

    with history_file.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0]),
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nTRAINING SUMMARY")
    print("-" * 55)
    print("Epochs executed:", len(history))
    print("Best epoch:", best_epoch)

    print("\nBEST CHECKPOINT VALIDATION METRICS:")

    for name, value in final_validation.items():

        print(f"{name}: {value:.8f}")

    print("\nSaved checkpoint:", checkpoint_file)
    print("Saved history:", history_file)

    print("Checkpoint reproduction: PASS")
    print("Verified field targets: 0")
    print("Test dataset evaluated: NO")
    print("Biological calibration: PENDING")
    print("EXPERIMENTAL FUSION TRAINING: PASS")


if __name__ == "__main__":
    main()
