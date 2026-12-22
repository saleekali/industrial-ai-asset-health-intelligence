
from pathlib import Path
import json
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.signal import resample_poly
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_paderborn import load_paderborn_recording


DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "paderborn" / "extracted"

METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "paderborn_recording_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "experiments" / "paderborn_fault_diagnosis_1d_cnn"
)

MODEL_DIR = OUTPUT_DIR / "models"

RANDOM_STATE = 42
N_SPLITS = 3

WINDOW_LENGTH = 4096
WINDOWS_PER_RECORDING = 4
DOWNSAMPLE_FACTOR = 4

BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.001

CLASS_NAMES = {
    0: "healthy",
    1: "outer_race",
    2: "inner_race",
    3: "combined_inner_outer",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class BearingCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(32, 64, kernel_size=9, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(64, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_recording_windows(signal, timestamps):
    """Uniformly resample, downsample and extract four signal windows."""

    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)

    if len(signal) != len(timestamps):
        raise ValueError("Signal and timestamps have different lengths.")

    if len(signal) < WINDOW_LENGTH * DOWNSAMPLE_FACTOR:
        raise ValueError("Recording is too short.")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite values.")

    if not np.isfinite(timestamps).all():
        raise ValueError("Timestamps contain non-finite values.")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps are not strictly increasing.")

    # Interpolate onto a uniform time grid.
    uniform_time = np.linspace(
        timestamps[0],
        timestamps[-1],
        num=len(signal),
    )

    uniform_signal = np.interp(
        uniform_time,
        timestamps,
        signal,
    )

    # Anti-aliased downsampling by a factor of four.
    downsampled = resample_poly(
        uniform_signal,
        up=1,
        down=DOWNSAMPLE_FACTOR,
    )

    maximum_start = len(downsampled) - WINDOW_LENGTH

    if maximum_start < 0:
        raise ValueError("Downsampled recording is too short.")

    starts = np.linspace(
        0,
        maximum_start,
        num=WINDOWS_PER_RECORDING,
        dtype=int,
    )

    windows = [
        downsampled[start:start + WINDOW_LENGTH].astype(np.float32)
        for start in starts
    ]

    return windows


def load_all_recording_windows():
    """Load readable recordings and create fixed-size CNN windows."""

    metadata = pd.read_csv(METADATA_PATH)

    required = {
        "bearing_id",
        "recording_id",
        "class_label",
    }

    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            f"Metadata is missing columns: {sorted(missing)}"
        )

    if metadata["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording IDs in metadata.")

    file_map = {}

    for path in DATA_ROOT.rglob("*.mat"):
        if path.stem in file_map:
            raise ValueError(
                f"Duplicate MAT recording ID: {path.stem}"
            )
        file_map[path.stem] = path

    windows = []
    window_metadata = []

    failed_recordings = []

    print("\nPREPARING VIBRATION WINDOWS")
    print("=" * 70)
    print(f"Metadata recordings: {len(metadata)}")
    print(f"Available MAT files: {len(file_map)}")

    for row in metadata.itertuples(index=False):
        recording_id = str(row.recording_id)
        bearing_id = str(row.bearing_id)
        class_label = int(row.class_label)

        file_path = file_map.get(recording_id)

        if file_path is None:
            failed_recordings.append({
                "recording_id": recording_id,
                "reason": "MAT file not found",
            })
            continue

        try:
            recording = load_paderborn_recording(file_path)

            signal_windows = prepare_recording_windows(
                recording["signal"],
                recording["timestamps"],
            )

            for window_index, window in enumerate(signal_windows):
                windows.append(window)

                window_metadata.append({
                    "bearing_id": bearing_id,
                    "recording_id": recording_id,
                    "class_label": class_label,
                    "window_index": window_index,
                })

        except Exception as error:
            failed_recordings.append({
                "recording_id": recording_id,
                "reason": str(error),
            })

    if not windows:
        raise RuntimeError("No vibration windows were generated.")

    X = np.stack(windows).astype(np.float32)
    window_df = pd.DataFrame(window_metadata)

    if not np.isfinite(X).all():
        raise ValueError("Generated windows contain NaN or infinity.")

    window_df.to_csv(
        OUTPUT_DIR / "window_metadata.csv",
        index=False,
    )

    pd.DataFrame(failed_recordings).to_csv(
        OUTPUT_DIR / "window_preparation_errors.csv",
        index=False,
    )

    print(f"Successful windows: {len(X)}")
    print(f"Successful recordings: {window_df['recording_id'].nunique()}")
    print(f"Bearings represented: {window_df['bearing_id'].nunique()}")
    print(f"Failed recordings: {len(failed_recordings)}")
    print(f"Window shape: {X.shape}")

    return X, window_df, failed_recordings


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
    }


def predict_probabilities(model, X, batch_size=BATCH_SIZE):
    model.eval()

    dataset = TensorDataset(
        torch.from_numpy(X).unsqueeze(1)
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_probabilities = []

    with torch.inference_mode():
        for (batch,) in loader:
            batch = batch.to(DEVICE)

            logits = model(batch)
            probabilities = torch.softmax(logits, dim=1)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    return np.concatenate(all_probabilities, axis=0)


def main():
    set_seed(RANDOM_STATE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("PADERBORN 1D CNN FAULT DIAGNOSIS")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    X_all, window_df, failed_recordings = (
        load_all_recording_windows()
    )

    bearing_table = (
        window_df.groupby("bearing_id")
        .agg(class_label=("class_label", "first"))
        .reset_index()
    )

    label_counts = (
        window_df.groupby("bearing_id")["class_label"].nunique()
    )

    if (label_counts != 1).any():
        raise ValueError("Inconsistent labels within bearings.")

    bearing_ids = bearing_table["bearing_id"].to_numpy()
    bearing_labels = bearing_table["class_label"].to_numpy()

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    window_predictions = []
    recording_predictions = []
    bearing_predictions = []
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(bearing_ids, bearing_labels),
        start=1,
    ):
        train_bearings = bearing_ids[train_idx]
        test_bearings = bearing_ids[test_idx]

        if set(train_bearings) & set(test_bearings):
            raise AssertionError("Bearing leakage detected.")

        train_mask = window_df["bearing_id"].isin(
            train_bearings
        ).to_numpy()

        test_mask = window_df["bearing_id"].isin(
            test_bearings
        ).to_numpy()

        train_window_idx = np.flatnonzero(train_mask)
        test_window_idx = np.flatnonzero(test_mask)

        X_train_raw = X_all[train_window_idx]
        X_test_raw = X_all[test_window_idx]

        y_train = window_df.iloc[
            train_window_idx
        ]["class_label"].to_numpy(dtype=np.int64)

        # Fit normalization on training windows only.
        train_mean = float(X_train_raw.mean())
        train_std = float(X_train_raw.std())

        if train_std < 1e-8:
            raise ValueError("Training signal standard deviation is too small.")

        X_train = (
            (X_train_raw - train_mean) / train_std
        ).astype(np.float32)

        X_test = (
            (X_test_raw - train_mean) / train_std
        ).astype(np.float32)

        train_bearing_labels = bearing_table[
            bearing_table["bearing_id"].isin(train_bearings)
        ]["class_label"].to_numpy()

        classes = np.array([0, 1, 2, 3])

        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=train_bearing_labels,
        )

        weights_tensor = torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=DEVICE,
        )

        train_dataset = TensorDataset(
            torch.from_numpy(X_train).unsqueeze(1),
            torch.from_numpy(y_train),
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            num_workers=0,
        )

        model = BearingCNN(num_classes=4).to(DEVICE)

        criterion = nn.CrossEntropyLoss(
            weight=weights_tensor
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=1e-4,
        )

        print(f"\nFOLD {fold}/{N_SPLITS}")
        print(f"Training bearings: {len(train_bearings)}")
        print(f"Test bearings: {len(test_bearings)}")
        print(f"Training windows: {len(X_train)}")
        print(f"Test windows: {len(X_test)}")

        # Fixed training duration; outer test data is never
        # used for early stopping or hyperparameter selection.
        for epoch in range(EPOCHS):
            model.train()

            total_loss = 0.0
            batches = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(DEVICE)
                batch_y = batch_y.to(DEVICE)

                optimizer.zero_grad()

                logits = model(batch_X)
                loss = criterion(logits, batch_y)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                batches += 1

            average_loss = total_loss / max(batches, 1)

            print(
                f"Epoch {epoch + 1:02d}/{EPOCHS} "
                f"- loss: {average_loss:.5f}"
            )

        # Save this fold's model and normalization parameters.
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "window_length": WINDOW_LENGTH,
                "windows_per_recording": WINDOWS_PER_RECORDING,
                "downsample_factor": DOWNSAMPLE_FACTOR,
                "train_mean": train_mean,
                "train_std": train_std,
                "class_names": CLASS_NAMES,
                "fold": fold,
            },
            MODEL_DIR / f"fold_{fold}.pth",
        )

        probabilities = predict_probabilities(
            model,
            X_test,
        )

        test_window_metadata = (
            window_df.iloc[test_window_idx].reset_index(drop=True)
        )

        window_result = test_window_metadata.copy()

        for class_id in range(4):
            window_result[f"probability_class_{class_id}"] = (
                probabilities[:, class_id]
            )

        window_predictions.append(window_result)

        probability_columns = [
            f"probability_class_{class_id}"
            for class_id in range(4)
        ]

        # First aggregate windows into recordings.
        recording_result = (
            window_result.groupby(
                ["bearing_id", "recording_id", "class_label"]
            )[probability_columns]
            .mean()
            .reset_index()
            .rename(columns={"class_label": "actual_class"})
        )

        recording_result["predicted_class"] = (
            recording_result[probability_columns]
            .to_numpy()
            .argmax(axis=1)
        )

        recording_result["outer_fold"] = fold

        recording_predictions.append(recording_result)

        # Then aggregate recordings into bearings.
        bearing_result = (
            recording_result.groupby("bearing_id")
            .agg(
                actual_class=("actual_class", "first"),
                **{
                    column: (column, "mean")
                    for column in probability_columns
                },
            )
            .reset_index()
        )

        bearing_result["predicted_class"] = (
            bearing_result[probability_columns]
            .to_numpy()
            .argmax(axis=1)
        )

        bearing_result["outer_fold"] = fold

        bearing_predictions.append(bearing_result)

        metrics = calculate_metrics(
            bearing_result["actual_class"],
            bearing_result["predicted_class"],
        )

        fold_metrics.append({
            "fold": fold,
            "training_bearings": len(train_bearings),
            "test_bearings": len(test_bearings),
            "training_windows": len(X_train),
            "test_windows": len(X_test),
            **metrics,
        })

        print(
            f"Fold accuracy: {metrics['accuracy']:.4f} | "
            f"Balanced accuracy: {metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f}"
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    window_oof = pd.concat(
        window_predictions,
        ignore_index=True,
    )

    recording_oof = pd.concat(
        recording_predictions,
        ignore_index=True,
    )

    bearing_oof = pd.concat(
        bearing_predictions,
        ignore_index=True,
    )

    fold_df = pd.DataFrame(fold_metrics)

    if bearing_oof["bearing_id"].duplicated().any():
        raise AssertionError("A bearing was evaluated more than once.")

    if set(bearing_oof["bearing_id"]) != set(bearing_ids):
        raise AssertionError("Some bearings are missing from OOF results.")

    pooled_metrics = calculate_metrics(
        bearing_oof["actual_class"],
        bearing_oof["predicted_class"],
    )

    pooled_confusion = confusion_matrix(
        bearing_oof["actual_class"],
        bearing_oof["predicted_class"],
        labels=[0, 1, 2, 3],
    )

    window_oof.to_csv(
        OUTPUT_DIR / "window_oof_predictions.csv",
        index=False,
    )

    recording_oof.to_csv(
        OUTPUT_DIR / "recording_oof_predictions.csv",
        index=False,
    )

    bearing_oof.to_csv(
        OUTPUT_DIR / "bearing_oof_predictions.csv",
        index=False,
    )

    fold_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    summary = {
        "experiment": "Paderborn 1D CNN fault diagnosis",
        "device": str(DEVICE),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "independent_bearings": int(len(bearing_table)),
        "successful_recordings": int(
            window_df["recording_id"].nunique()
        ),
        "failed_recordings": len(failed_recordings),
        "windows": int(len(X_all)),
        "window_length": WINDOW_LENGTH,
        "windows_per_recording": WINDOWS_PER_RECORDING,
        "downsample_factor": DOWNSAMPLE_FACTOR,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "cross_validation": {
            "method": "StratifiedKFold on unique bearing IDs",
            "folds": N_SPLITS,
            "random_state": RANDOM_STATE,
        },
        "evaluation_unit": (
            "Mean window probabilities per recording, "
            "then mean recording probabilities per bearing"
        ),
        "pooled_bearing_metrics": pooled_metrics,
        "confusion_matrix": pooled_confusion.tolist(),
        "limitations": [
            "Only 32 independent bearings are available.",
            "Only three independent combined-fault bearings are available.",
            "Four windows per recording are sampled at evenly spaced positions.",
            "The model uses fixed training epochs without outer-test-based early stopping.",
            "Results are internal cross-validation, not external validation.",
        ],
    }

    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("POOLED BEARING-LEVEL RESULTS")
    print("=" * 70)

    for name, value in pooled_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print("Rows = actual; columns = predicted")

    print(
        pd.DataFrame(
            pooled_confusion,
            index=[CLASS_NAMES[i] for i in range(4)],
            columns=[CLASS_NAMES[i] for i in range(4)],
        ).to_string()
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            bearing_oof["actual_class"],
            bearing_oof["predicted_class"],
            labels=[0, 1, 2, 3],
            target_names=[CLASS_NAMES[i] for i in range(4)],
            zero_division=0,
        )
    )

    print("\nAll independent bearings evaluated exactly once.")
    print("Results saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
