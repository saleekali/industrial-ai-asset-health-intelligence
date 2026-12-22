
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets
from src.preprocessing.rul import add_test_rul
from src.rul_prediction.train_lstm import RUL_LSTM
from src.rul_prediction.lstm_sequences import create_engine_sequences


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RF_MODEL_PATH = MODEL_DIR / "random_forest_fd001.joblib"
XGB_MODEL_PATH = MODEL_DIR / "xgboost_fd001.joblib"

LSTM_MODEL_PATH = MODEL_DIR / "lstm_fd001.pth"
LSTM_SCALER_PATH = MODEL_DIR / "lstm_fd001_scaler.joblib"

PREDICTIONS_PATH = OUTPUT_DIR / "official_test_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "official_test_metrics.json"
PLOT_PATH = OUTPUT_DIR / "official_test_model_comparison.png"

BATCH_SIZE = 64
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# METRICS
# ============================================================

def nasa_score(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:

    errors = predicted - actual

    scores = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0,
    )

    return float(np.sum(scores))


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have equal, non-zero lengths.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual RUL values contain NaN or infinity.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain NaN or infinity.")

    errors = predicted - actual

    score = nasa_score(actual, predicted)

    return {
        "sample_count": int(len(actual)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "nasa_score": score,
        "mean_nasa_score": float(score / len(actual)),
    }


# ============================================================
# CHECK REQUIRED MODEL FILES
# ============================================================

def check_model_files() -> None:

    required_files = [
        RF_MODEL_PATH,
        XGB_MODEL_PATH,
        LSTM_MODEL_PATH,
        LSTM_SCALER_PATH,
    ]

    missing_files = [
        path for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required model files are missing:\n"
            + "\n".join(str(path) for path in missing_files)
        )


# ============================================================
# LOAD OFFICIAL TEST DATA
# ============================================================

def load_official_test_data():

    print("\nLoading NASA C-MAPSS FD001 data...")

    train_df, test_df, rul_df = load_fd001()

    print(f"Training rows: {len(train_df):,}")
    print(f"Official test rows: {len(test_df):,}")
    print(f"Official test engines: {test_df['unit_number'].nunique()}")
    print(f"Official RUL records: {len(rul_df)}")

    if test_df["unit_number"].nunique() != 100:
        raise ValueError("Expected 100 official test engines.")

    if rul_df["unit_number"].nunique() != 100:
        raise ValueError("Expected 100 official RUL records.")

    return train_df, test_df, rul_df


# ============================================================
# PREPARE RANDOM FOREST AND XGBOOST INPUT
# ============================================================

def prepare_tree_test_data(
    train_df,
    test_df,
    rul_df,
):

    print("\nPreparing tree-model test features...")

    _, test_dataset, feature_columns = build_rul_datasets(
        train_df,
        test_df,
        rul_df,
    )

    test_dataset = (
        test_dataset
        .sort_values("unit_number")
        .reset_index(drop=True)
    )

    if test_dataset["unit_number"].nunique() != 100:
        raise ValueError(
            "Tree-model input does not contain exactly 100 test engines."
        )

    if test_dataset["unit_number"].duplicated().any():
        raise ValueError(
            "Tree-model input contains duplicate engine records."
        )

    if not set(feature_columns).issubset(test_dataset.columns):
        raise ValueError("Some expected tree-model features are missing.")

    X_test = test_dataset[feature_columns].copy()

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError(
            "Tree-model test features contain NaN or infinity."
        )

    actual_rul_map = (
        rul_df
        .set_index("unit_number")["true_rul"]
        .to_dict()
    )

    actual = (
        test_dataset["unit_number"]
        .map(actual_rul_map)
        .to_numpy(dtype=np.float64)
    )

    if np.isnan(actual).any():
        raise ValueError("Official RUL values could not be aligned.")

    return (
        test_dataset["unit_number"].to_numpy(dtype=int),
        X_test,
        actual,
        feature_columns,
    )


# ============================================================
# RANDOM FOREST AND XGBOOST PREDICTIONS
# ============================================================

def predict_tree_models(
    X_test,
):

    print("\nLoading Random Forest...")
    random_forest = joblib.load(RF_MODEL_PATH)

    print("Loading XGBoost...")
    xgboost = joblib.load(XGB_MODEL_PATH)

    print("\nGenerating Random Forest predictions...")

    rf_raw = np.asarray(
        random_forest.predict(X_test),
        dtype=np.float64,
    )

    print("Generating XGBoost predictions...")

    xgb_raw = np.asarray(
        xgboost.predict(X_test),
        dtype=np.float64,
    )

    return {
        "Random Forest": rf_raw,
        "XGBoost": xgb_raw,
    }


# ============================================================
# PREPARE OFFICIAL LSTM TEST SEQUENCES
# ============================================================

def prepare_lstm_test_sequences(
    test_df,
    rul_df,
):

    print("\nPreparing LSTM official test sequences...")

    checkpoint = torch.load(
        LSTM_MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    feature_columns = checkpoint["feature_columns"]

    sequence_length = int(
        checkpoint["sequence_length"]
    )

    scaler = joblib.load(LSTM_SCALER_PATH)

    if len(feature_columns) != int(checkpoint["input_size"]):
        raise ValueError(
            "Checkpoint input size does not match saved feature list."
        )

    if scaler.n_features_in_ != len(feature_columns):
        raise ValueError(
            "Saved scaler feature count does not match checkpoint."
        )

    missing_features = [
        column for column in feature_columns
        if column not in test_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing LSTM test features: {missing_features}"
        )

    # Attach official RUL labels for evaluation metadata.
    # These labels are never passed to the LSTM as input features.
    test_with_rul = add_test_rul(
        test_df,
        rul_df,
        target_column="rul",
    )

    test_scaled = test_with_rul.copy()

    # Use the exact scaler fitted during LSTM training.
    test_scaled[feature_columns] = scaler.transform(
        test_with_rul[feature_columns]
    )

    X_all, _, metadata = create_engine_sequences(
        test_scaled,
        feature_columns,
        sequence_length=sequence_length,
    )

    # Select only the final available sequence from each engine.
    # This corresponds to the official NASA test RUL definition.
    final_cycles = (
        metadata
        .groupby("unit_number")["cycle"]
        .transform("max")
    )

    final_mask = (
        metadata["cycle"].to_numpy() == final_cycles.to_numpy()
    )

    X_final = X_all[final_mask]

    final_metadata = (
        metadata.loc[final_mask]
        .sort_values("unit_number")
        .reset_index(drop=True)
    )

    if len(final_metadata) != 100:
        raise ValueError(
            f"Expected 100 final test sequences, found {len(final_metadata)}."
        )

    if final_metadata["unit_number"].nunique() != 100:
        raise ValueError(
            "Final LSTM sequences do not cover all 100 engines."
        )

    # Confirm the attached targets match the official RUL file.
    official_rul_map = (
        rul_df
        .set_index("unit_number")["true_rul"]
        .to_dict()
    )

    expected_actual = (
        final_metadata["unit_number"]
        .map(official_rul_map)
        .to_numpy(dtype=np.float64)
    )

    actual_from_sequences = (
        final_metadata["actual_rul"]
        .to_numpy(dtype=np.float64)
    )

    if not np.allclose(
        actual_from_sequences,
        expected_actual,
    ):
        raise ValueError(
            "LSTM test targets do not match official NASA RUL values."
        )

    if not np.isfinite(X_final).all():
        raise ValueError(
            "Final LSTM test sequences contain NaN or infinity."
        )

    print(f"LSTM features: {len(feature_columns)}")
    print(f"Sequence length: {sequence_length}")
    print(f"Final test sequences: {len(X_final)}")
    print(f"Sequence shape: {X_final.shape}")

    return (
        X_final,
        final_metadata,
        checkpoint,
    )


# ============================================================
# LOAD LSTM AND GENERATE PREDICTIONS
# ============================================================

def predict_lstm(
    X_test,
    checkpoint,
):

    print("\nLoading trained LSTM model...")

    model = RUL_LSTM(
        input_size=int(checkpoint["input_size"]),
        hidden_size=int(checkpoint["hidden_size"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    dataset = TensorDataset(
        torch.from_numpy(
            np.asarray(X_test, dtype=np.float32)
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    predictions = []

    print(f"Prediction device: {DEVICE}")

    with torch.no_grad():

        for (batch_x,) in loader:

            batch_x = batch_x.to(DEVICE)

            batch_predictions = model(batch_x)

            predictions.append(
                batch_predictions.cpu().numpy()
            )

    raw_predictions = np.concatenate(predictions)

    if len(raw_predictions) != len(X_test):
        raise ValueError(
            "LSTM prediction count does not match test sequence count."
        )

    return raw_predictions


# ============================================================
# SAVE PREDICTIONS AND METRICS
# ============================================================

def save_results(
    engine_ids,
    actual,
    raw_predictions,
):

    output = pd.DataFrame({
        "unit_number": engine_ids,
        "actual_rul": actual,
    })

    metrics = {}

    for model_name, raw_values in raw_predictions.items():

        raw_values = np.asarray(
            raw_values,
            dtype=np.float64,
        )

        if len(raw_values) != len(output):
            raise ValueError(
                f"{model_name} prediction count does not match test engines."
            )

        clipped_values = np.maximum(
            raw_values,
            0.0,
        )

        output[
            f"{model_name.lower().replace(' ', '_')}_predicted_raw"
        ] = raw_values

        output[
            f"{model_name.lower().replace(' ', '_')}_predicted"
        ] = clipped_values

        metrics[model_name] = calculate_metrics(
            actual,
            clipped_values,
        )

    output.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    report = {
        "dataset": "NASA C-MAPSS FD001 official test set",
        "evaluation_type": "Independent official test evaluation",
        "test_engines": int(len(output)),
        "prediction_policy": (
            "Negative RUL predictions clipped to zero for reported metrics. "
            "Raw predictions are retained in the CSV."
        ),
        "training_policy": (
            "Existing saved models evaluated without retraining or tuning "
            "on the official test set."
        ),
        "models": metrics,
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    return output, metrics


# ============================================================
# MODEL COMPARISON PLOT
# ============================================================

def create_comparison_plot(metrics):

    model_names = list(metrics.keys())

    mae_values = [
        metrics[name]["mae"]
        for name in model_names
    ]

    rmse_values = [
        metrics[name]["rmse"]
        for name in model_names
    ]

    nasa_values = [
        metrics[name]["nasa_score"]
        for name in model_names
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5),
    )

    chart_data = [
        (axes[0], mae_values, "MAE", "Error (cycles)"),
        (axes[1], rmse_values, "RMSE", "Error (cycles)"),
        (axes[2], nasa_values, "NASA Score", "Lower is better"),
    ]

    for axis, values, title, ylabel in chart_data:

        bars = axis.bar(
            model_names,
            values,
        )

        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(
            axis="y",
            alpha=0.3,
        )

        axis.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
        )

        axis.tick_params(
            axis="x",
            rotation=15,
        )

    fig.suptitle(
        "Official NASA C-MAPSS FD001 Test Performance",
        fontsize=14,
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("OFFICIAL NASA C-MAPSS FD001 TEST EVALUATION")
    print("=" * 70)

    check_model_files()

    train_df, test_df, rul_df = load_official_test_data()

    (
        engine_ids,
        X_tree,
        actual_tree,
        tree_features,
    ) = prepare_tree_test_data(
        train_df,
        test_df,
        rul_df,
    )

    tree_predictions = predict_tree_models(
        X_tree
    )

    (
        X_lstm,
        lstm_metadata,
        checkpoint,
    ) = prepare_lstm_test_sequences(
        test_df,
        rul_df,
    )

    lstm_predictions = predict_lstm(
        X_lstm,
        checkpoint,
    )

    # Verify that tree and LSTM predictions refer to
    # exactly the same engines and actual RUL values.
    lstm_engine_ids = (
        lstm_metadata["unit_number"]
        .to_numpy(dtype=int)
    )

    lstm_actual = (
        lstm_metadata["actual_rul"]
        .to_numpy(dtype=np.float64)
    )

    if not np.array_equal(
        engine_ids,
        lstm_engine_ids,
    ):
        raise ValueError(
            "Tree and LSTM predictions have different engine ordering."
        )

    if not np.allclose(
        actual_tree,
        lstm_actual,
    ):
        raise ValueError(
            "Tree and LSTM actual RUL values do not match."
        )

    all_predictions = {
        **tree_predictions,
        "LSTM": lstm_predictions,
    }

    output, metrics = save_results(
        engine_ids,
        actual_tree,
        all_predictions,
    )

    create_comparison_plot(
        metrics
    )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("OFFICIAL TEST RESULTS")
    print("=" * 70)

    for model_name, result in metrics.items():

        print(f"\n{model_name}")
        print("-" * 45)
        print(f"Test engines: {result['sample_count']}")
        print(f"MAE: {result['mae']:.4f}")
        print(f"RMSE: {result['rmse']:.4f}")
        print(f"NASA score: {result['nasa_score']:.4f}")
        print(
            f"Mean NASA score: "
            f"{result['mean_nasa_score']:.4f}"
        )

    print("\nSAVED OUTPUTS")
    print("-" * 45)
    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Metrics: {METRICS_PATH}")
    print(f"Comparison plot: {PLOT_PATH}")

    print("\nOfficial test evaluation completed successfully.")


if __name__ == "__main__":
    main()
