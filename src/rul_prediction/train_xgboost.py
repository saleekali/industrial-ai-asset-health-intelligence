
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_fd001.joblib"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "xgboost_fd001"
)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
FIXED_CYCLE = 100


# ---------------------------------------------------------
# NASA C-MAPSS SCORING FUNCTION
# ---------------------------------------------------------

def calculate_nasa_score(actual, predicted):
    """
    Calculate the asymmetric NASA C-MAPSS scoring function.

    Error = predicted RUL - actual RUL.
    Positive errors represent RUL overestimation.
    Negative errors represent RUL underestimation.
    """

    errors = np.asarray(predicted) - np.asarray(actual)

    scores = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1,
        np.exp(errors / 10.0) - 1,
    )

    return float(np.sum(scores))


# ---------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------

def prepare_data():

    print("\nLoading NASA C-MAPSS FD001...")

    train_df, test_df, rul_df = load_fd001()

    training_dataset, _, feature_columns = build_rul_datasets(
        train_df,
        test_df,
        rul_df,
    )

    X = training_dataset[feature_columns]
    y = training_dataset["rul"]
    groups = training_dataset["unit_number"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    train_indices, validation_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices]
    X_validation = X.iloc[validation_indices]

    y_train = y.iloc[train_indices]
    y_validation = y.iloc[validation_indices]

    train_dataset = training_dataset.iloc[
        train_indices
    ].copy()

    validation_dataset = training_dataset.iloc[
        validation_indices
    ].copy()

    train_engine_ids = sorted(
        train_dataset["unit_number"].unique().tolist()
    )

    validation_engine_ids = sorted(
        validation_dataset["unit_number"].unique().tolist()
    )

    print("\nDATA SPLIT")
    print(f"Training rows: {len(X_train)}")
    print(f"Validation rows: {len(X_validation)}")
    print(f"Training engines: {len(train_engine_ids)}")
    print(f"Validation engines: {len(validation_engine_ids)}")
    print(f"Features: {len(feature_columns)}")

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        validation_dataset,
        feature_columns,
        train_engine_ids,
        validation_engine_ids,
    )


# ---------------------------------------------------------
# MODEL DEFINITION
# ---------------------------------------------------------

def build_model():

    model = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "xgboost",
                XGBRegressor(
                    objective="reg:squarederror",
                    n_estimators=500,
                    learning_rate=0.03,
                    max_depth=4,
                    min_child_weight=3,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.0,
                    reg_lambda=5.0,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    tree_method="hist",
                    eval_metric="rmse",
                ),
            ),
        ]
    )

    return model


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluate_model(
    model,
    X_validation,
    y_validation,
    validation_dataset,
):

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(
        y_validation,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validation,
            predictions,
        )
    )

    nasa_score = calculate_nasa_score(
        y_validation,
        predictions,
    )

    prediction_df = pd.DataFrame({
        "unit_number": validation_dataset["unit_number"].values,
        "cycle": validation_dataset["cycle"].values,
        "actual_rul": y_validation.values,
        "predicted_rul": predictions,
    })

    prediction_df["prediction_error"] = (
        prediction_df["predicted_rul"]
        - prediction_df["actual_rul"]
    )

    prediction_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    # Fixed-cycle-100 validation
    fixed_cycle_df = prediction_df[
        prediction_df["cycle"] == FIXED_CYCLE
    ].copy()

    if fixed_cycle_df["unit_number"].nunique() != 20:
        raise ValueError(
            "Expected 20 validation engines at cycle 100. "
            f"Found {fixed_cycle_df['unit_number'].nunique()}."
        )

    fixed_cycle_mae = mean_absolute_error(
        fixed_cycle_df["actual_rul"],
        fixed_cycle_df["predicted_rul"],
    )

    fixed_cycle_rmse = np.sqrt(
        mean_squared_error(
            fixed_cycle_df["actual_rul"],
            fixed_cycle_df["predicted_rul"],
        )
    )

    fixed_cycle_nasa_score = calculate_nasa_score(
        fixed_cycle_df["actual_rul"],
        fixed_cycle_df["predicted_rul"],
    )

    fixed_cycle_df.to_csv(
        OUTPUT_DIR / "fixed_cycle_100_predictions.csv",
        index=False,
    )

    metrics = {
        "model": "XGBoost Regressor",
        "dataset": "NASA C-MAPSS FD001",
        "random_state": RANDOM_STATE,
        "validation_method": "Engine-wise GroupShuffleSplit",
        "training_engines": 80,
        "validation_engines": 20,
        "feature_count": len(X_validation.columns),
        "cycle_level": {
            "mae": float(mae),
            "rmse": float(rmse),
            "nasa_score": float(nasa_score),
            "prediction_count": int(len(predictions)),
        },
        "fixed_cycle_100": {
            "mae": float(fixed_cycle_mae),
            "rmse": float(fixed_cycle_rmse),
            "nasa_score": float(fixed_cycle_nasa_score),
            "engine_count": int(
                fixed_cycle_df["unit_number"].nunique()
            ),
        },
    }

    with open(
        OUTPUT_DIR / "validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    return metrics


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("XGBOOST - NASA C-MAPSS FD001 RUL PREDICTION")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        validation_dataset,
        feature_columns,
        train_engine_ids,
        validation_engine_ids,
    ) = prepare_data()

    print("\nBuilding XGBoost model...")

    model = build_model()

    print("\nTraining XGBoost...")
    model.fit(
        X_train,
        y_train,
    )

    print("\nSaving trained model...")

    joblib.dump(
        model,
        MODEL_PATH,
    )

    split_information = {
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "training_engine_ids": train_engine_ids,
        "validation_engine_ids": validation_engine_ids,
    }

    with open(
        OUTPUT_DIR / "validation_engine_split.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            split_information,
            file,
            indent=4,
        )

    print("\nEvaluating XGBoost...")

    metrics = evaluate_model(
        model,
        X_validation,
        y_validation,
        validation_dataset,
    )

    print("\nCYCLE-LEVEL VALIDATION")
    print(f"MAE: {metrics['cycle_level']['mae']:.4f}")
    print(f"RMSE: {metrics['cycle_level']['rmse']:.4f}")
    print(
        f"NASA Score: "
        f"{metrics['cycle_level']['nasa_score']:.4f}"
    )

    print("\nFIXED CYCLE 100 VALIDATION")
    print(f"MAE: {metrics['fixed_cycle_100']['mae']:.4f}")
    print(f"RMSE: {metrics['fixed_cycle_100']['rmse']:.4f}")
    print(
        f"NASA Score: "
        f"{metrics['fixed_cycle_100']['nasa_score']:.4f}"
    )

    print("\nSAVED FILES")
    print(f"Model: {MODEL_PATH}")
    print(f"Experiments: {OUTPUT_DIR}")

    print("\nXGBoost training and evaluation completed.")


if __name__ == "__main__":
    main()
