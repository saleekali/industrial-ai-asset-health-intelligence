
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "random_forest_fd001"

MODEL_PATH = MODEL_DIR / "random_forest_fd001.joblib"
METRICS_PATH = EXPERIMENT_DIR / "validation_metrics.json"
PREDICTIONS_PATH = EXPERIMENT_DIR / "validation_predictions.csv"
SPLIT_PATH = EXPERIMENT_DIR / "validation_engine_split.json"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

MODEL_CONFIG = {
    "n_estimators": 300,
    "max_features": 0.7,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# ---------------------------------------------------------
# 2. NASA SCORING FUNCTION
# ---------------------------------------------------------

def nasa_scoring_function(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Calculate the asymmetric NASA C-MAPSS scoring function.

    Positive error means overprediction.
    Negative error means underprediction.

    Underprediction uses a penalty denominator of 13.
    Overprediction uses a penalty denominator of 10.

    Lower scores are better.
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("Actual and predicted RUL arrays must have the same shape.")

    if y_true.size == 0:
        raise ValueError("Cannot calculate NASA score for empty arrays.")

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("RUL values must be finite.")

    errors = y_pred - y_true

    penalties = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0,
    )

    return float(np.sum(penalties))


# ---------------------------------------------------------
# 3. LOAD AND BUILD THE RUL DATASETS
# ---------------------------------------------------------

def prepare_datasets():
    """
    Load NASA FD001 and build the training and test
    feature datasets.

    The official test dataset is prepared but is not
    used for validation or model fitting.
    """

    train_raw, test_raw, rul_raw = load_fd001()

    training_dataset, test_dataset, feature_columns = (
        build_rul_datasets(
            train_raw,
            test_raw,
            rul_raw,
        )
    )

    if training_dataset.empty:
        raise ValueError("The training dataset is empty.")

    if test_dataset.empty:
        raise ValueError("The official test dataset is empty.")

    if not feature_columns:
        raise ValueError("No model features were generated.")

    required_columns = {"unit_number", "cycle", "rul"}

    if not required_columns.issubset(training_dataset.columns):
        raise ValueError("Training dataset is missing required columns.")

    if not required_columns.issubset(test_dataset.columns):
        raise ValueError("Test dataset is missing required columns.")

    missing_features = (
        set(feature_columns)
        - set(training_dataset.columns)
    )

    if missing_features:
        raise ValueError(
            f"Missing training features: {sorted(missing_features)}"
        )

    if not set(feature_columns).issubset(test_dataset.columns):
        raise ValueError("Training and test feature definitions do not match.")

    X = training_dataset[feature_columns].copy()
    y = training_dataset["rul"].copy()
    groups = training_dataset["unit_number"].copy()

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError("Training RUL targets contain invalid values.")

    if (y < 0).any():
        raise ValueError("Training RUL targets cannot be negative.")

    return training_dataset, test_dataset, feature_columns, X, y, groups


# ---------------------------------------------------------
# 4. ENGINE-WISE TRAINING / VALIDATION SPLIT
# ---------------------------------------------------------

def split_by_engine(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
):
    """
    Split complete engine trajectories into training
    and validation groups.

    No engine appears in both groups.
    """

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    train_indices, validation_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices].copy()
    X_validation = X.iloc[validation_indices].copy()

    y_train = y.iloc[train_indices].copy()
    y_validation = y.iloc[validation_indices].copy()

    train_engine_ids = sorted(
        groups.iloc[train_indices].unique().tolist()
    )

    validation_engine_ids = sorted(
        groups.iloc[validation_indices].unique().tolist()
    )

    overlap = set(train_engine_ids) & set(validation_engine_ids)

    if overlap:
        raise RuntimeError(
            f"Engine leakage detected: {sorted(overlap)}"
        )

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        train_engine_ids,
        validation_engine_ids,
    )


# ---------------------------------------------------------
# 5. BUILD THE RANDOM FOREST PIPELINE
# ---------------------------------------------------------

def create_model() -> Pipeline:
    """
    Create a preprocessing and Random Forest pipeline.

    Median imputation is fitted only on training data.
    """

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "random_forest",
                RandomForestRegressor(**MODEL_CONFIG),
            ),
        ]
    )


# ---------------------------------------------------------
# 6. MODEL EVALUATION
# ---------------------------------------------------------

def evaluate_model(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:
    """
    Calculate regression and NASA benchmark metrics.
    """

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = float(
        np.sqrt(mean_squared_error(actual, predicted))
    )

    nasa_score = nasa_scoring_function(actual, predicted)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "nasa_score": float(nasa_score),
        "mean_nasa_score": float(nasa_score / len(actual)),
        "number_of_predictions": int(len(actual)),
    }


# ---------------------------------------------------------
# 7. SAVE EXPERIMENT OUTPUTS
# ---------------------------------------------------------

def save_experiment(
    model: Pipeline,
    metrics: dict,
    predictions: pd.DataFrame,
    train_engine_ids: list[int],
    validation_engine_ids: list[int],
    feature_columns: list[str],
) -> None:
    """
    Save the trained pipeline, metrics, predictions
    and engine split information.
    """

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    split_information = {
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "training_engine_ids": train_engine_ids,
        "validation_engine_ids": validation_engine_ids,
        "number_of_training_engines": len(train_engine_ids),
        "number_of_validation_engines": len(validation_engine_ids),
        "feature_count": len(feature_columns),
        "features": feature_columns,
    }

    with SPLIT_PATH.open("w", encoding="utf-8") as file:
        json.dump(split_information, file, indent=4)


# ---------------------------------------------------------
# 8. MAIN TRAINING WORKFLOW
# ---------------------------------------------------------

def main() -> None:

    print("=" * 65)
    print("INDUSTRIAL AI - RANDOM FOREST RUL PREDICTION")
    print("NASA C-MAPSS FD001")
    print("=" * 65)

    print("\n[1/6] Loading and preparing datasets...")

    (
        training_dataset,
        test_dataset,
        feature_columns,
        X,
        y,
        groups,
    ) = prepare_datasets()

    print(f"Training rows: {len(training_dataset):,}")
    print(f"Official test engines: {len(test_dataset):,}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Training engines: {groups.nunique()}")

    print("\n[2/6] Splitting data by engine...")

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        train_engine_ids,
        validation_engine_ids,
    ) = split_by_engine(X, y, groups)

    print(f"Training engines: {len(train_engine_ids)}")
    print(f"Validation engines: {len(validation_engine_ids)}")
    print(f"Training observations: {len(X_train):,}")
    print(f"Validation observations: {len(X_validation):,}")

    print("\n[3/6] Creating Random Forest pipeline...")

    model = create_model()

    print("\n[4/6] Training model...")

    model.fit(X_train, y_train)

    print("Model training completed.")

    print("\n[5/6] Evaluating validation predictions...")

    validation_predictions = model.predict(X_validation)

    metrics = evaluate_model(
        y_validation,
        validation_predictions,
    )

    prediction_results = pd.DataFrame({
        "unit_number": training_dataset.iloc[
            X_validation.index
        ]["unit_number"].to_numpy()
        if X_validation.index.equals(training_dataset.index)
        else groups.loc[X_validation.index].to_numpy(),
        "cycle": training_dataset.loc[
            X_validation.index, "cycle"
        ].to_numpy(),
        "actual_rul": y_validation.to_numpy(),
        "predicted_rul": validation_predictions,
    })

    prediction_results["prediction_error"] = (
        prediction_results["predicted_rul"]
        - prediction_results["actual_rul"]
    )

    print("\nValidation results:")
    print("-" * 40)
    print(f"MAE:               {metrics['mae']:.4f}")
    print(f"RMSE:              {metrics['rmse']:.4f}")
    print(f"NASA score:        {metrics['nasa_score']:.4f}")
    print(f"Mean NASA score:   {metrics['mean_nasa_score']:.4f}")
    print(f"Predictions:       {metrics['number_of_predictions']}")

    print("\n[6/6] Saving model and experiment results...")

    save_experiment(
        model=model,
        metrics=metrics,
        predictions=prediction_results,
        train_engine_ids=train_engine_ids,
        validation_engine_ids=validation_engine_ids,
        feature_columns=feature_columns,
    )

    print("\nSaved files:")
    print(f"Model:       {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Metrics:     {METRICS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Predictions:{PREDICTIONS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Split:       {SPLIT_PATH.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 65)
    print("RANDOM FOREST BASELINE EXPERIMENT COMPLETED")
    print("=" * 65)

    print(
        "\nNote: The official NASA test dataset was not used "
        "for model fitting or validation."
    )


if __name__ == "__main__":
    main()
