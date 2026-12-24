
"""
Train the structurally constrained WOFOST-LSTM model.

Uses the same historical datasets and training protocol
as the original experimental fusion models.

Simulated physical targets are not verified field targets.
No test evaluation or calibrated yield prediction.
"""

import argparse
import csv
import math
from pathlib import Path

import torch

from .constrained_fusion_model import (
    ConstrainedPhysicsFusionLSTM,
)

from .fusion_loss import FusionTrainingLoss

from .train_fusion_lstm import (
    DATA_DIR,
    SEED,
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    MIN_DELTA,
    sha256,
    require,
    validate_dataset,
    forward_loss,
    evaluate,
)


PHYSICAL_WEIGHT = 0.01
PHYSICS_WEIGHT = 0.01

ARCHITECTURE = "constrained_fusion_v1"


def verify_constraints(model, partition):

    model.eval()

    with torch.no_grad():

        predictions = model(
            partition["satellite"],
            partition["physical"],
            partition["physical_mask"],
        )

        physical = predictions["physical"]
        ndvi = predictions["ndvi"]

        require(
            torch.isfinite(physical).all(),
            "Non-finite physical predictions.",
        )

        require(
            torch.isfinite(ndvi).all(),
            "Non-finite NDVI predictions.",
        )

        require(
            (ndvi.abs() <= 1).all(),
            "Invalid NDVI predictions.",
        )

        require(
            (physical >= 0).all(),
            "Negative physical predictions.",
        )

        require(
            (physical[:, 4] <= physical[:, 1]).all(),
            "Storage consistency violation.",
        )

        total_components = (
            physical[:, 2]
            + physical[:, 3]
            + physical[:, 4]
        )

        require(
            torch.allclose(
                physical[:, 1],
                total_components,
                atol=0.001,
                rtol=1e-6,
            ),
            "Biomass conservation violation.",
        )

        residual = (
            physical[:, 1]
            - physical[:, 2]
            - physical[:, 3]
            - physical[:, 4]
        )

        return {
            "samples_checked": len(physical),

            "negative_physical_values":
                int((physical < 0).sum().item()),

            "storage_violations":
                int(
                    (
                        physical[:, 4]
                        > physical[:, 1]
                    ).sum().item()
                ),

            "maximum_balance_error_kg_ha":
                residual.abs().max().item(),

            "balance_mae_kg_ha":
                residual.abs().mean().item(),
        }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train constrained experimental fusion."
        )
    )

    parser.add_argument(
        "--mode",
        choices=["potential", "water_limited"],
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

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

    model = ConstrainedPhysicsFusionLSTM(
        **model_config
    )

    criterion = FusionTrainingLoss(
        physical_target_weight=PHYSICAL_WEIGHT,
        physics_weight=PHYSICS_WEIGHT,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print("CONSTRAINED FUSION LSTM TRAINING")
    print("-" * 55)
    print("Architecture:", ARCHITECTURE)
    print("Production mode:", args.mode)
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

    print("Physical weight:", PHYSICAL_WEIGHT)
    print("Physics weight:", PHYSICS_WEIGHT)
    print("Training method: full batch")
    print("Checkpoint criterion: validation NDVI MSE")
    print("Physical supervision: SIMULATED ONLY")

    initial_constraints = verify_constraints(
        model,
        validation,
    )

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
            "Missing or invalid gradients.",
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
                f"{val_metrics['physics_loss']:.3e}"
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

    train_constraints = verify_constraints(
        model,
        train,
    )

    validation_constraints = verify_constraints(
        model,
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
        output_dir / "constrained_fusion_lstm_best.pt"
    )

    checkpoint = {
        "architecture": ARCHITECTURE,
        "model_state_dict": best_state,
        "model_config": model_config,
        "production_mode": args.mode,
        "dataset_sha256": dataset_hash,
        "dataset_path": str(data_file),
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "training_method": "full_batch",
        "physical_target_weight": PHYSICAL_WEIGHT,
        "physics_weight": PHYSICS_WEIGHT,
        "best_epoch": best_epoch,
        "checkpoint_criterion":
            "validation_ndvi_mse",
        "satellite_features":
            data["satellite_features"],
        "physical_features":
            data["physical_features"],
        "season_splits":
            data["season_splits"],
        "initial_validation_metrics": initial,
        "initial_validation_constraints":
            initial_constraints,
        "training_metrics": final_train,
        "validation_metrics": final_validation,
        "training_constraints": train_constraints,
        "validation_constraints":
            validation_constraints,
        "data_status":
            "experimental_simulation_based_fusion",
        "biological_calibration": "pending",
        "verified_field_targets": False,
        "test_evaluated": False,
        "validated_yield_model": False,
    }

    with checkpoint_file.open("xb") as file:

        torch.save(checkpoint, file)

    history_file = (
        output_dir / "constrained_training_history.csv"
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

    print("\nTRAINING STRUCTURAL CONSTRAINTS:")

    for name, value in train_constraints.items():

        print(f"{name}: {value}")

    print("\nVALIDATION STRUCTURAL CONSTRAINTS:")

    for name, value in validation_constraints.items():

        print(f"{name}: {value}")

    print("\nSaved checkpoint:", checkpoint_file)
    print("Saved history:", history_file)

    print("Checkpoint reproduction: PASS")
    print("Hard physical constraints: PASS")
    print("Verified field targets: 0")
    print("Test dataset evaluated: NO")
    print("Biological calibration: PENDING")
    print("CONSTRAINED FUSION TRAINING: PASS")


if __name__ == "__main__":
    main()
