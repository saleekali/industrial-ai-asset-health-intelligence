
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_fd001.joblib"

EXPERIMENT_DIR = (
    PROJECT_ROOT / "experiments" / "random_forest_fd001"
)

SPLIT_PATH = EXPERIMENT_DIR / "validation_engine_split.json"

OUTPUT_DIR = EXPERIMENT_DIR / "fixed_cycle_100"

OBSERVATION_CYCLE = 100


# ---------------------------------------------------------
# 2. NASA SCORING FUNCTION
# ---------------------------------------------------------

def nasa_scoring_function(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Calculate the asymmetric NASA C-MAPSS scoring function.

    Negative error: underprediction, denominator 13.
    Positive error: overprediction, denominator 10.

    Lower scores are better.
    """

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted arrays must have matching shapes."
        )

    if actual.size == 0:
        raise ValueError("Cannot calculate a score on empty arrays.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual RUL values must be finite.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predicted RUL values must be finite.")

    errors = predicted - actual

    penalties = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0,
    )

    return float(np.sum(penalties))


# ---------------------------------------------------------
# 3. LOAD SAVED MODEL AND VALIDATION SPLIT
# ---------------------------------------------------------

def load_experiment():
    required_files = [
        MODEL_PATH,
        SPLIT_PATH,
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    model = joblib.load(MODEL_PATH)

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split_information = json.load(file)

    training_engine_ids = set(
        split_information["training_engine_ids"]
    )

    validation_engine_ids = set(
        split_information["validation_engine_ids"]
    )

    if not training_engine_ids or not validation_engine_ids:
        raise ValueError("Training or validation engine IDs are empty.")

    overlap = training_engine_ids & validation_engine_ids

    if overlap:
        raise ValueError(
            f"Engine leakage detected: {sorted(overlap)}"
        )

    if len(validation_engine_ids) != 20:
        raise ValueError(
            "Expected the original 20 validation engines, "
            f"but found {len(validation_engine_ids)}."
        )

    return model, split_information, validation_engine_ids


# ---------------------------------------------------------
# 4. REBUILD THE VALIDATION FEATURE DATASET
# ---------------------------------------------------------

def prepare_fixed_cycle_data(
    validation_engine_ids: set[int],
    expected_features: list[str],
) -> pd.DataFrame:
    """
    Rebuild the training trajectories using the same
    feature engineering pipeline.

    Select exactly one observation at cycle 100
    for each held-out validation engine.
    """

    train_raw, test_raw, rul_raw = load_fd001()

    training_dataset, _, feature_columns = build_rul_datasets(
        train_raw,
        test_raw,
        rul_raw,
    )

    if feature_columns != expected_features:
        raise ValueError(
            "Rebuilt feature columns do not match the saved "
            "model experiment feature definitions."
        )

    validation_data = training_dataset[
        training_dataset["unit_number"].isin(
            validation_engine_ids
        )
    ].copy()

    if validation_data.empty:
        raise ValueError("No validation engine records were found.")

    selected = validation_data[
        validation_data["cycle"] == OBSERVATION_CYCLE
    ].copy()

    selected = selected.sort_values(
        "unit_number"
    ).reset_index(drop=True)

    selected_engine_ids = set(
        selected["unit_number"].astype(int).tolist()
    )

    if selected_engine_ids != validation_engine_ids:
        missing = validation_engine_ids - selected_engine_ids

        raise ValueError(
            "Some validation engines do not have the requested "
            f"observation cycle. Missing engines: {sorted(missing)}"
        )

    if selected["unit_number"].nunique() != len(validation_engine_ids):
        raise ValueError(
            "Expected exactly one observation per validation engine."
        )

    if (selected["rul"] <= 0).any():
        raise ValueError(
            "Fixed-cycle evaluation requires positive actual RUL."
        )

    if not (selected["cycle"] == OBSERVATION_CYCLE).all():
        raise ValueError("Selected observations contain an incorrect cycle.")

    if not np.isfinite(
        selected["rul"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Actual RUL values contain non-finite values.")

    return selected


# ---------------------------------------------------------
# 5. EVALUATION METRICS
# ---------------------------------------------------------

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("Invalid actual and predicted arrays.")

    return {
        "mae": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "nasa_score": nasa_scoring_function(
            actual,
            predicted,
        ),
        "mean_nasa_score": float(
            nasa_scoring_function(actual, predicted) / len(actual)
        ),
        "number_of_engines": int(len(actual)),
    }


# ---------------------------------------------------------
# 6. SAVE RESULTS
# ---------------------------------------------------------

def save_results(
    predictions: pd.DataFrame,
    metrics: dict,
    split_information: dict,
) -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = (
        OUTPUT_DIR / "fixed_cycle_100_predictions.csv"
    )

    metrics_path = (
        OUTPUT_DIR / "fixed_cycle_100_metrics.json"
    )

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    report = {
        "experiment": "Random Forest Fixed-Cycle-100 Validation",
        "dataset": "NASA C-MAPSS FD001",
        "model": "Previously trained Random Forest Regressor",
        "observation_cycle": OBSERVATION_CYCLE,
        "training_engine_count": len(
            split_information["training_engine_ids"]
        ),
        "validation_engine_count": len(
            split_information["validation_engine_ids"]
        ),
        "validation_method": "Engine-wise holdout",
        "prediction_method": (
            "One prediction per unseen validation engine "
            "using features available at cycle 100."
        ),
        "negative_predictions_clipped_to_zero": True,
        "metrics": metrics,
        "official_nasa_test_evaluated": False,
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)


# ---------------------------------------------------------
# 7. MAIN WORKFLOW
# ---------------------------------------------------------

def main() -> None:

    print("=" * 65)
    print("INDUSTRIAL AI - FIXED-CYCLE-100 VALIDATION")
    print("NASA C-MAPSS FD001 - RANDOM FOREST")
    print("=" * 65)

    print("\n[1/5] Loading saved model and validation split...")

    model, split_information, validation_engine_ids = (
        load_experiment()
    )

    feature_columns = split_information["features"]

    print(f"Training engines: {len(split_information['training_engine_ids'])}")
    print(f"Validation engines: {len(validation_engine_ids)}")
    print(f"Model features: {len(feature_columns)}")

    print("\n[2/5] Preparing cycle-100 validation observations...")

    selected = prepare_fixed_cycle_data(
        validation_engine_ids,
        feature_columns,
    )

    X_validation = selected[feature_columns].copy()
    y_actual = selected["rul"].to_numpy(dtype=float)

    print(f"Observation cycle: {OBSERVATION_CYCLE}")
    print(f"Selected validation engines: {len(selected)}")

    print("\n[3/5] Generating predictions using the saved model...")

    raw_predictions = model.predict(X_validation)

    if not np.isfinite(raw_predictions).all():
        raise ValueError("Model produced non-finite predictions.")

    # RUL cannot be negative. Preserve raw predictions for transparency.
    clipped_predictions = np.maximum(raw_predictions, 0.0)

    results = pd.DataFrame({
        "unit_number": selected["unit_number"].astype(int),
        "cycle": selected["cycle"].astype(int),
        "actual_rul": y_actual,
        "predicted_rul_raw": raw_predictions,
        "predicted_rul": clipped_predictions,
    })

    results["prediction_error"] = (
        results["predicted_rul"] - results["actual_rul"]
    )

    print("Predictions generated successfully.")

    print("\n[4/5] Calculating fixed-cycle evaluation metrics...")

    metrics = calculate_metrics(
        y_actual,
        clipped_predictions,
    )

    raw_metrics = calculate_metrics(
        y_actual,
        raw_predictions,
    )

    metrics["raw_prediction_metrics"] = raw_metrics
    metrics["clipped_prediction_metrics"] = {
        key: value
        for key, value in metrics.items()
        if key != "raw_prediction_metrics"
    }

    print("\nFixed-cycle-100 validation results:")
    print("-" * 45)
    print(f"MAE:              {metrics['mae']:.4f}")
    print(f"RMSE:             {metrics['rmse']:.4f}")
    print(f"NASA score:       {metrics['nasa_score']:.4f}")
    print(f"Mean NASA score:  {metrics['mean_nasa_score']:.4f}")
    print(f"Engines:          {metrics['number_of_engines']}")

    print("\n[5/5] Saving experiment results...")

    save_results(
        predictions=results,
        metrics=metrics,
        split_information=split_information,
    )

    print("\nSaved files:")
    print(
        OUTPUT_DIR.relative_to(PROJECT_ROOT)
        / "fixed_cycle_100_predictions.csv"
    )
    print(
        OUTPUT_DIR.relative_to(PROJECT_ROOT)
        / "fixed_cycle_100_metrics.json"
    )

    print("\n" + "=" * 65)
    print("FIXED-CYCLE-100 VALIDATION COMPLETED")
    print("=" * 65)

    print(
        "\nNote: These are held-out validation results. "
        "The official NASA test set has not been evaluated."
    )


if __name__ == "__main__":
    main()
