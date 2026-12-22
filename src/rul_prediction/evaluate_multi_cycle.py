
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import GroupShuffleSplit

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets
from src.rul_prediction.lstm_sequences import build_lstm_datasets
from src.rul_prediction.train_lstm import RUL_LSTM


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"

RF_DIR = EXPERIMENT_DIR / "random_forest_fd001"
XGB_DIR = EXPERIMENT_DIR / "xgboost_fd001"
LSTM_DIR = EXPERIMENT_DIR / "lstm_fd001"

OUTPUT_DIR = EXPERIMENT_DIR / "multi_cycle_comparison_fd001"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RF_MODEL_PATH = MODEL_DIR / "random_forest_fd001.joblib"
XGB_MODEL_PATH = MODEL_DIR / "xgboost_fd001.joblib"
LSTM_MODEL_PATH = MODEL_DIR / "lstm_fd001.pth"

CYCLES_TO_EVALUATE = [80, 100, 120]

RANDOM_SEED = 42
SEQUENCE_LENGTH = 30
BATCH_SIZE = 64


# ============================================================
# METRICS
# ============================================================

def nasa_score(actual, predicted):
    errors = predicted - actual

    scores = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0,
    )

    return float(np.sum(scores))


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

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
# LOAD AND RECREATE VALIDATION ENGINE SPLIT
# ============================================================

def load_validation_engine_ids():

    train_df, _, _ = load_fd001()

    engine_ids = train_df["unit_number"].unique()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED,
    )

    train_indices, validation_indices = next(
        splitter.split(
            train_df,
            groups=train_df["unit_number"],
        )
    )

    validation_engine_ids = set(
        train_df.iloc[validation_indices]["unit_number"].unique()
    )

    training_engine_ids = set(
        train_df.iloc[train_indices]["unit_number"].unique()
    )

    if training_engine_ids & validation_engine_ids:
        raise ValueError("Training and validation engine overlap detected.")

    print(f"Total training engines: {len(engine_ids)}")
    print(f"Training engines: {len(training_engine_ids)}")
    print(f"Validation engines: {len(validation_engine_ids)}")

    return validation_engine_ids


# ============================================================
# PREPARE TREE MODEL DATA
# ============================================================

def prepare_tree_validation_data(validation_engine_ids):

    train_df, test_df, rul_df = load_fd001()

    training_dataset, _, feature_columns = build_rul_datasets(
        train_df,
        test_df,
        rul_df,
    )

    validation_data = training_dataset[
        training_dataset["unit_number"].isin(
            validation_engine_ids
        )
    ].copy()

    validation_data = validation_data.sort_values(
        ["unit_number", "cycle"]
    ).reset_index(drop=True)

    if validation_data.empty:
        raise ValueError("No validation data found for tree models.")

    return validation_data, feature_columns


# ============================================================
# LOAD TREE MODELS
# ============================================================

def load_tree_models():

    print("\nLoading Random Forest...")
    rf_model = joblib.load(RF_MODEL_PATH)

    print("Loading XGBoost...")
    xgb_model = joblib.load(XGB_MODEL_PATH)

    return {
        "Random Forest": rf_model,
        "XGBoost": xgb_model,
    }


# ============================================================
# LOAD LSTM MODEL
# ============================================================

def load_lstm_model(device):

    checkpoint = torch.load(
        LSTM_MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model = RUL_LSTM(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, checkpoint


# ============================================================
# GENERATE LSTM VALIDATION PREDICTIONS
# ============================================================

def predict_lstm_sequences(
    model,
    X_validation,
    device,
):

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X_validation), BATCH_SIZE):

            end = start + BATCH_SIZE

            batch = torch.tensor(
                X_validation[start:end],
                dtype=torch.float32,
                device=device,
            )

            batch_predictions = model(batch)

            predictions.extend(
                batch_predictions.cpu().numpy().tolist()
            )

    return np.asarray(predictions, dtype=np.float64)


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 70)
    print("MULTI-CYCLE MODEL EVALUATION - NASA C-MAPSS FD001")
    print("=" * 70)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nComputing device: {device}")

    # --------------------------------------------------------
    # VALIDATION ENGINE SPLIT
    # --------------------------------------------------------

    print("\nRecreating validation engine split...")

    validation_engine_ids = load_validation_engine_ids()

    # --------------------------------------------------------
    # TREE MODEL DATA
    # --------------------------------------------------------

    print("\nPreparing Random Forest and XGBoost data...")

    tree_validation, tree_feature_columns = (
        prepare_tree_validation_data(validation_engine_ids)
    )

    tree_models = load_tree_models()

    # --------------------------------------------------------
    # LSTM DATA
    # --------------------------------------------------------

    print("\nLoading LSTM sequences...")

    lstm_data = build_lstm_datasets(
        sequence_length=SEQUENCE_LENGTH
    )

    lstm_validation_metadata = (
        lstm_data["validation_metadata"]
        .reset_index(drop=True)
    )

    lstm_engine_ids = set(
        lstm_data["validation_engine_ids"]
    )

    if lstm_engine_ids != validation_engine_ids:
        raise ValueError(
            "LSTM and tree models do not use identical validation engines."
        )

    lstm_model, checkpoint = load_lstm_model(device)

    if checkpoint["sequence_length"] != SEQUENCE_LENGTH:
        raise ValueError("LSTM sequence length does not match checkpoint.")

    lstm_predictions = predict_lstm_sequences(
        lstm_model,
        lstm_data["X_validation"],
        device,
    )

    if len(lstm_predictions) != len(lstm_validation_metadata):
        raise ValueError(
            "LSTM predictions and validation metadata do not align."
        )

    lstm_validation_metadata["predicted_rul_raw"] = (
        lstm_predictions
    )

    lstm_validation_metadata["predicted_rul"] = np.maximum(
        lstm_predictions,
        0.0,
    )

    # --------------------------------------------------------
    # EVALUATE EACH CYCLE
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("MULTI-CYCLE EVALUATION")
    print("=" * 70)

    all_results = []
    all_predictions = []

    for cycle in CYCLES_TO_EVALUATE:

        print(f"\nEvaluating cycle {cycle}...")
        print("-" * 70)

        # Tree model observations at the selected cycle.
        tree_cycle = tree_validation[
            tree_validation["cycle"] == cycle
        ].copy()

        tree_cycle = tree_cycle.sort_values(
            "unit_number"
        ).reset_index(drop=True)

        # LSTM sequence ending at the selected cycle.
        lstm_cycle = lstm_validation_metadata[
            lstm_validation_metadata["cycle"] == cycle
        ].copy()

        lstm_cycle = lstm_cycle.sort_values(
            "unit_number"
        ).reset_index(drop=True)

        expected_engines = len(validation_engine_ids)

        if len(tree_cycle) != expected_engines:
            raise ValueError(
                f"Tree models have {len(tree_cycle)} observations "
                f"at cycle {cycle}; expected {expected_engines}."
            )

        if len(lstm_cycle) != expected_engines:
            raise ValueError(
                f"LSTM has {len(lstm_cycle)} observations "
                f"at cycle {cycle}; expected {expected_engines}."
            )

        # Confirm identical engine order and targets.
        if not np.array_equal(
            tree_cycle["unit_number"].to_numpy(),
            lstm_cycle["unit_number"].to_numpy(),
        ):
            raise ValueError(
                f"Engine mismatch at cycle {cycle}."
            )

        if not np.allclose(
            tree_cycle["rul"].to_numpy(),
            lstm_cycle["actual_rul"].to_numpy(),
        ):
            raise ValueError(
                f"Actual RUL targets differ at cycle {cycle}."
            )

        actual = tree_cycle["rul"].to_numpy(
            dtype=np.float64
        )

        # ----------------------------------------------------
        # RANDOM FOREST AND XGBOOST
        # ----------------------------------------------------

        X_tree = tree_cycle[tree_feature_columns]

        for model_name, model in tree_models.items():

            raw_predictions = model.predict(X_tree)

            predictions = np.maximum(
                raw_predictions,
                0.0,
            )

            metrics = calculate_metrics(
                actual,
                predictions,
            )

            all_results.append({
                "cycle": cycle,
                "model": model_name,
                **metrics,
            })

            for index, row in tree_cycle.iterrows():

                all_predictions.append({
                    "cycle": cycle,
                    "model": model_name,
                    "unit_number": int(row["unit_number"]),
                    "actual_rul": float(actual[index]),
                    "predicted_rul_raw": float(raw_predictions[index]),
                    "predicted_rul": float(predictions[index]),
                })

            print(
                f"{model_name:15s} | "
                f"MAE: {metrics['mae']:.4f} | "
                f"RMSE: {metrics['rmse']:.4f} | "
                f"NASA: {metrics['nasa_score']:.4f}"
            )

        # ----------------------------------------------------
        # LSTM
        # ----------------------------------------------------

        lstm_actual = lstm_cycle["actual_rul"].to_numpy(
            dtype=np.float64
        )

        lstm_raw = lstm_cycle["predicted_rul_raw"].to_numpy(
            dtype=np.float64
        )

        lstm_predicted = lstm_cycle["predicted_rul"].to_numpy(
            dtype=np.float64
        )

        lstm_metrics = calculate_metrics(
            lstm_actual,
            lstm_predicted,
        )

        all_results.append({
            "cycle": cycle,
            "model": "LSTM",
            **lstm_metrics,
        })

        for index, row in lstm_cycle.iterrows():

            all_predictions.append({
                "cycle": cycle,
                "model": "LSTM",
                "unit_number": int(row["unit_number"]),
                "actual_rul": float(lstm_actual[index]),
                "predicted_rul_raw": float(lstm_raw[index]),
                "predicted_rul": float(lstm_predicted[index]),
            })

        print(
            f"{'LSTM':15s} | "
            f"MAE: {lstm_metrics['mae']:.4f} | "
            f"RMSE: {lstm_metrics['rmse']:.4f} | "
            f"NASA: {lstm_metrics['nasa_score']:.4f}"
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    predictions_df = pd.DataFrame(all_predictions)

    results_df.to_csv(
        OUTPUT_DIR / "multi_cycle_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "multi_cycle_predictions.csv",
        index=False,
    )

    results_json = {
        "dataset": "NASA C-MAPSS FD001",
        "evaluation_type": "Held-out engine multi-cycle validation",
        "cycles": CYCLES_TO_EVALUATE,
        "validation_engine_count": len(validation_engine_ids),
        "validation_engines": sorted(
            int(engine_id)
            for engine_id in validation_engine_ids
        ),
        "models": ["Random Forest", "XGBoost", "LSTM"],
        "negative_prediction_policy": (
            "Raw predictions retained in CSV; negative predictions "
            "clipped to zero for metrics."
        ),
        "results": all_results,
        "limitations": (
            "These are validation results, not official NASA test-set "
            "benchmark results. The models use different feature "
            "representations."
        ),
    }

    with open(
        OUTPUT_DIR / "multi_cycle_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results_json,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # COMPARISON CHARTS
    # --------------------------------------------------------

    for metric in ["mae", "rmse", "nasa_score"]:

        plt.figure(figsize=(10, 6))

        for model_name in [
            "Random Forest",
            "XGBoost",
            "LSTM",
        ]:

            model_results = results_df[
                results_df["model"] == model_name
            ].sort_values("cycle")

            plt.plot(
                model_results["cycle"],
                model_results[metric],
                marker="o",
                linewidth=2,
                label=model_name,
            )

        plt.xlabel("Observation Cycle")
        plt.ylabel(metric.upper())
        plt.title(
            f"Model Comparison Across Observation Cycles: "
            f"{metric.upper()}"
        )

        plt.xticks(CYCLES_TO_EVALUATE)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"multi_cycle_{metric}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("MULTI-CYCLE EVALUATION COMPLETED")
    print("=" * 70)

    print("\nMETRICS SUMMARY")
    print(results_df.to_string(index=False))

    print("\nSAVED FILES")
    print(f"Output directory: {OUTPUT_DIR}")
    print(" - multi_cycle_metrics.csv")
    print(" - multi_cycle_metrics.json")
    print(" - multi_cycle_predictions.csv")
    print(" - multi_cycle_mae.png")
    print(" - multi_cycle_rmse.png")
    print(" - multi_cycle_nasa_score.png")

    print("\nMulti-cycle evaluation completed successfully.")


if __name__ == "__main__":
    main()
