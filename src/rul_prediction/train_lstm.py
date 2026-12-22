
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.rul_prediction.lstm_sequences import build_lstm_datasets


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42

SEQUENCE_LENGTH = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 8

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "lstm_fd001"
MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "lstm_fd001.pth"
SCALER_PATH = MODEL_DIR / "lstm_fd001_scaler.joblib"
CONFIG_PATH = OUTPUT_DIR / "model_config.json"
HISTORY_PATH = OUTPUT_DIR / "training_history.csv"
METRICS_PATH = OUTPUT_DIR / "validation_metrics.json"
PREDICTIONS_PATH = OUTPUT_DIR / "validation_predictions.csv"
FIXED_PREDICTIONS_PATH = OUTPUT_DIR / "fixed_cycle_100_predictions.csv"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LSTM MODEL
# ============================================================

class RUL_LSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)

        # Use the final time step's hidden representation.
        final_output = output[:, -1, :]

        prediction = self.regressor(final_output)

        return prediction.squeeze(1)


# ============================================================
# NASA SCORING FUNCTION
# ============================================================

def nasa_score(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    """
    NASA asymmetric scoring function.

    Over-prediction and under-prediction have different penalties.
    """

    errors = predicted - actual

    scores = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0,
    )

    return float(np.sum(scores))


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    errors = predicted - actual

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    score = nasa_score(actual, predicted)

    return {
        "sample_count": int(len(actual)),
        "mae": mae,
        "rmse": rmse,
        "nasa_score": score,
        "mean_nasa_score": float(score / len(actual)),
    }


# ============================================================
# TRAINING AND VALIDATION FUNCTIONS
# ============================================================

def run_training_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in loader:

        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(batch_x)

        loss = criterion(predictions, batch_y)

        loss.backward()

        # Prevent excessively large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        batch_size = batch_x.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def run_validation_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray]:

    model.eval()

    total_loss = 0.0
    total_samples = 0

    predictions_list = []

    with torch.no_grad():

        for batch_x, batch_y in loader:

            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            predictions = model(batch_x)

            loss = criterion(predictions, batch_y)

            batch_size = batch_x.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions_list.append(
                predictions.detach().cpu().numpy()
            )

    average_loss = total_loss / total_samples

    predictions_array = np.concatenate(predictions_list)

    return average_loss, predictions_array


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main() -> None:

    set_seed()

    print("=" * 65)
    print("LSTM TRAINING - NASA C-MAPSS FD001")
    print("=" * 65)

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nCOMPUTING DEVICE")
    print("-" * 65)
    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            "GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )
    else:
        print("CUDA unavailable. Training will use CPU.")

    # --------------------------------------------------------
    # LOAD SEQUENCE DATA
    # --------------------------------------------------------

    print("\nLoading prepared LSTM sequences...")

    data = build_lstm_datasets(
        sequence_length=SEQUENCE_LENGTH
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_validation = data["X_validation"]
    y_validation = data["y_validation"]

    train_metadata = data["train_metadata"].reset_index(drop=True)
    validation_metadata = data["validation_metadata"].reset_index(drop=True)

    feature_columns = data["feature_columns"]

    print("\nDATASET INFORMATION")
    print("-" * 65)
    print(f"Training sequences: {len(X_train)}")
    print(f"Validation sequences: {len(X_validation)}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Input features: {len(feature_columns)}")
    print(f"Training engines: {len(data['train_engine_ids'])}")
    print(f"Validation engines: {len(data['validation_engine_ids'])}")

    if set(data["train_engine_ids"]) & set(data["validation_engine_ids"]):
        raise ValueError("Training and validation engines overlap.")

    if len(X_train) != len(y_train):
        raise ValueError("Training sequence and target counts differ.")

    if len(X_validation) != len(y_validation):
        raise ValueError("Validation sequence and target counts differ.")

    if len(validation_metadata) != len(y_validation):
        raise ValueError("Validation metadata and target counts differ.")

    if not np.isfinite(X_train).all():
        raise ValueError("Training sequences contain NaN or infinity.")

    if not np.isfinite(X_validation).all():
        raise ValueError("Validation sequences contain NaN or infinity.")

    if not np.isfinite(y_train).all() or not np.isfinite(y_validation).all():
        raise ValueError("Targets contain NaN or infinity.")

    input_size = X_train.shape[2]

    # --------------------------------------------------------
    # PYTORCH DATASETS
    # --------------------------------------------------------

    print("\nPreparing PyTorch DataLoaders...")

    train_dataset = TensorDataset(
        torch.from_numpy(
            np.asarray(X_train, dtype=np.float32)
        ),
        torch.from_numpy(
            np.asarray(y_train, dtype=np.float32)
        ),
    )

    validation_dataset = TensorDataset(
        torch.from_numpy(
            np.asarray(X_validation, dtype=np.float32)
        ),
        torch.from_numpy(
            np.asarray(y_validation, dtype=np.float32)
        ),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # INITIALIZE MODEL
    # --------------------------------------------------------

    print("\nInitializing LSTM model...")

    model = RUL_LSTM(
        input_size=input_size,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nMODEL CONFIGURATION")
    print("-" * 65)
    print(f"Input size: {input_size}")
    print(f"Hidden size: {HIDDEN_SIZE}")
    print(f"LSTM layers: {NUM_LAYERS}")
    print(f"Dropout: {DROPOUT}")
    print(f"Trainable parameters: {total_parameters:,}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Maximum epochs: {MAX_EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print("\nStarting LSTM training...")
    print("=" * 65)

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    best_model_state = None

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss = run_training_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        validation_loss, _ = run_validation_epoch(
            model,
            validation_loader,
            criterion,
            device,
        )

        scheduler.step(validation_loss)

        train_rmse = float(np.sqrt(train_loss))
        validation_rmse = float(np.sqrt(validation_loss))

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "train_rmse": train_rmse,
            "validation_rmse": validation_rmse,
            "learning_rate": current_lr,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train RMSE: {train_rmse:.4f} | "
            f"Validation RMSE: {validation_rmse:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_epoch = epoch

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print(
                "\nEarly stopping triggered. "
                f"Best epoch: {best_epoch}"
            )
            break

    if best_model_state is None:
        raise RuntimeError("Training did not produce a valid model.")

    # --------------------------------------------------------
    # RESTORE BEST MODEL
    # --------------------------------------------------------

    model.load_state_dict(best_model_state)
    model.eval()

    print("\nBest model restored.")
    print(f"Best epoch: {best_epoch}")

    # --------------------------------------------------------
    # SAVE MODEL AND SCALER
    # --------------------------------------------------------

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": input_size,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "sequence_length": SEQUENCE_LENGTH,
            "feature_columns": feature_columns,
            "best_epoch": best_epoch,
            "random_seed": RANDOM_SEED,
        },
        MODEL_PATH,
    )

    joblib.dump(
        data["scaler"],
        SCALER_PATH,
    )

    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset": "NASA C-MAPSS FD001",
                "model": "Two-layer LSTM",
                "input_size": input_size,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "sequence_length": SEQUENCE_LENGTH,
                "feature_columns": feature_columns,
                "best_epoch": best_epoch,
                "training_engines": data["train_engine_ids"],
                "validation_engines": data["validation_engine_ids"],
                "random_seed": RANDOM_SEED,
            },
            file,
            indent=4,
        )

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # VALIDATION PREDICTIONS
    # --------------------------------------------------------

    print("\nGenerating validation predictions...")

    validation_loss, raw_predictions = run_validation_epoch(
        model,
        validation_loader,
        criterion,
        device,
    )

    clipped_predictions = np.maximum(
        raw_predictions,
        0.0,
    )

    actual = np.asarray(
        y_validation,
        dtype=np.float64,
    )

    validation_metrics = calculate_metrics(
        actual,
        clipped_predictions,
    )

    validation_output = validation_metadata.copy()

    validation_output["actual_rul"] = actual
    validation_output["predicted_rul_raw"] = raw_predictions
    validation_output["predicted_rul"] = clipped_predictions

    validation_output.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # FIXED CYCLE 100 EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating fixed cycle 100...")

    cycle_100_mask = (
        validation_output["cycle"] == 100
    )

    fixed_cycle_data = validation_output.loc[
        cycle_100_mask
    ].copy()

    fixed_cycle_data = fixed_cycle_data.sort_values(
        "unit_number"
    ).reset_index(drop=True)

    if len(fixed_cycle_data) != len(data["validation_engine_ids"]):
        raise ValueError(
            "Expected exactly one cycle-100 prediction "
            "for every validation engine."
        )

    if fixed_cycle_data["unit_number"].nunique() != len(
        data["validation_engine_ids"]
    ):
        raise ValueError(
            "Cycle-100 predictions do not cover all validation engines."
        )

    fixed_cycle_metrics = calculate_metrics(
        fixed_cycle_data["actual_rul"].to_numpy(),
        fixed_cycle_data["predicted_rul"].to_numpy(),
    )

    fixed_cycle_data.to_csv(
        FIXED_PREDICTIONS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    results = {
        "dataset": "NASA C-MAPSS FD001",
        "model": "LSTM",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "sequence_length": SEQUENCE_LENGTH,
        "input_features": input_size,
        "training_engines": len(data["train_engine_ids"]),
        "validation_engines": len(data["validation_engine_ids"]),
        "training_sequences": len(X_train),
        "validation_sequences": len(X_validation),
        "validation_loss": float(validation_loss),
        "cycle_level_validation": validation_metrics,
        "fixed_cycle_100_validation": fixed_cycle_metrics,
        "evaluation_note": (
            "Held-out engine validation. "
            "Fixed cycle 100 results are not the official NASA test benchmark."
        ),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # TRAINING HISTORY PLOT
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    plt.figure(figsize=(10, 6))

    plt.plot(
        history_df["epoch"],
        history_df["train_rmse"],
        label="Training RMSE",
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_rmse"],
        label="Validation RMSE",
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label=f"Best epoch: {best_epoch}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("RMSE (cycles)")
    plt.title("LSTM Training and Validation RMSE")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "training_history.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("LSTM TRAINING COMPLETED")
    print("=" * 65)

    print("\nBEST MODEL")
    print("-" * 65)
    print(f"Best epoch: {best_epoch}")
    print(f"Device: {device}")

    print("\nCYCLE-LEVEL VALIDATION")
    print("-" * 65)
    print(f"MAE: {validation_metrics['mae']:.4f}")
    print(f"RMSE: {validation_metrics['rmse']:.4f}")
    print(f"NASA score: {validation_metrics['nasa_score']:.4f}")
    print(
        "Mean NASA score: "
        f"{validation_metrics['mean_nasa_score']:.4f}"
    )

    print("\nFIXED CYCLE 100 VALIDATION")
    print("-" * 65)
    print(f"Engines: {fixed_cycle_metrics['sample_count']}")
    print(f"MAE: {fixed_cycle_metrics['mae']:.4f}")
    print(f"RMSE: {fixed_cycle_metrics['rmse']:.4f}")
    print(f"NASA score: {fixed_cycle_metrics['nasa_score']:.4f}")
    print(
        "Mean NASA score: "
        f"{fixed_cycle_metrics['mean_nasa_score']:.4f}"
    )

    print("\nSAVED FILES")
    print("-" * 65)
    print(f"Model: {MODEL_PATH}")
    print(f"Scaler: {SCALER_PATH}")
    print(f"Configuration: {CONFIG_PATH}")
    print(f"Training history: {HISTORY_PATH}")
    print(f"Metrics: {METRICS_PATH}")
    print(f"Validation predictions: {PREDICTIONS_PATH}")
    print(f"Cycle-100 predictions: {FIXED_PREDICTIONS_PATH}")
    print(f"Training plot: {OUTPUT_DIR / 'training_history.png'}")

    print("\nLSTM training pipeline completed successfully.")


if __name__ == "__main__":
    main()
