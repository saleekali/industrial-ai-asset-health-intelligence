
from pathlib import Path
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RANDOM_FOREST_PATH = (
    PROJECT_ROOT / "models" / "random_forest_fd001.joblib"
)

XGBOOST_PATH = (
    PROJECT_ROOT / "models" / "xgboost_fd001.joblib"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "model_comparison_fd001"
)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
FIXED_CYCLE = 100


# ---------------------------------------------------------
# NASA SCORING FUNCTION
# ---------------------------------------------------------

def calculate_nasa_score(actual, predicted):

    errors = (
        np.asarray(predicted)
        - np.asarray(actual)
    )

    scores = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1,
        np.exp(errors / 10.0) - 1,
    )

    return float(np.sum(scores))


# ---------------------------------------------------------
# PREPARE IDENTICAL VALIDATION DATA
# ---------------------------------------------------------

def prepare_validation_data():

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

    _, validation_indices = next(
        splitter.split(X, y, groups=groups)
    )

    validation_dataset = training_dataset.iloc[
        validation_indices
    ].copy()

    fixed_cycle_data = validation_dataset[
        validation_dataset["cycle"] == FIXED_CYCLE
    ].copy()

    fixed_cycle_data = fixed_cycle_data.sort_values(
        "unit_number"
    ).reset_index(drop=True)

    if fixed_cycle_data["unit_number"].nunique() != 20:
        raise ValueError(
            "Expected 20 validation engines at cycle 100. "
            f"Found {fixed_cycle_data['unit_number'].nunique()}."
        )

    X_fixed = fixed_cycle_data[feature_columns]
    y_actual = fixed_cycle_data["rul"].to_numpy()

    print(f"Validation engines: {len(fixed_cycle_data)}")
    print(f"Features: {len(feature_columns)}")
    print(f"Fixed cycle: {FIXED_CYCLE}")

    return (
        fixed_cycle_data,
        X_fixed,
        y_actual,
        feature_columns,
    )


# ---------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------

def evaluate_predictions(actual, raw_predictions):

    clipped_predictions = np.maximum(
        raw_predictions,
        0,
    )

    mae = mean_absolute_error(
        actual,
        clipped_predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            clipped_predictions,
        )
    )

    nasa_score = calculate_nasa_score(
        actual,
        clipped_predictions,
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "nasa_score": float(nasa_score),
        "negative_predictions_before_clipping": int(
            np.sum(raw_predictions < 0)
        ),
    }, clipped_predictions


# ---------------------------------------------------------
# COMPARISON CHART
# ---------------------------------------------------------

def create_comparison_chart(metrics):

    metric_names = [
        "MAE",
        "RMSE",
        "NASA Score",
    ]

    random_forest_values = [
        metrics["Random Forest"]["mae"],
        metrics["Random Forest"]["rmse"],
        metrics["Random Forest"]["nasa_score"],
    ]

    xgboost_values = [
        metrics["XGBoost"]["mae"],
        metrics["XGBoost"]["rmse"],
        metrics["XGBoost"]["nasa_score"],
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    bars_rf = ax.bar(
        x - width / 2,
        random_forest_values,
        width,
        label="Random Forest",
    )

    bars_xgb = ax.bar(
        x + width / 2,
        xgboost_values,
        width,
        label="XGBoost",
    )

    ax.set_title(
        "Random Forest vs XGBoost - Fixed Cycle 100"
    )

    ax.set_ylabel("Metric value")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)

    ax.legend()

    ax.bar_label(
        bars_rf,
        fmt="%.2f",
        padding=3,
        fontsize=8,
    )

    ax.bar_label(
        bars_xgb,
        fmt="%.2f",
        padding=3,
        fontsize=8,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("RANDOM FOREST VS XGBOOST MODEL COMPARISON")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not RANDOM_FOREST_PATH.exists():
        raise FileNotFoundError(RANDOM_FOREST_PATH)

    if not XGBOOST_PATH.exists():
        raise FileNotFoundError(XGBOOST_PATH)

    (
        fixed_cycle_data,
        X_fixed,
        y_actual,
        feature_columns,
    ) = prepare_validation_data()

    print("\nLoading trained models...")

    random_forest = joblib.load(
        RANDOM_FOREST_PATH
    )

    xgboost = joblib.load(
        XGBOOST_PATH
    )

    print("\nGenerating predictions...")

    rf_raw_predictions = random_forest.predict(
        X_fixed
    )

    xgb_raw_predictions = xgboost.predict(
        X_fixed
    )

    rf_metrics, rf_predictions = evaluate_predictions(
        y_actual,
        rf_raw_predictions,
    )

    xgb_metrics, xgb_predictions = evaluate_predictions(
        y_actual,
        xgb_raw_predictions,
    )

    metrics = {
        "dataset": "NASA C-MAPSS FD001",
        "validation_protocol": (
            "Engine-wise GroupShuffleSplit, "
            "20 held-out engines, cycle 100"
        ),
        "random_state": RANDOM_STATE,
        "engine_count": int(
            fixed_cycle_data["unit_number"].nunique()
        ),
        "feature_count": len(feature_columns),
        "negative_prediction_policy": (
            "Predictions clipped to zero before scoring"
        ),
        "Random Forest": rf_metrics,
        "XGBoost": xgb_metrics,
    }

    # Save individual engine predictions.
    predictions_df = pd.DataFrame({
        "unit_number": fixed_cycle_data["unit_number"],
        "cycle": fixed_cycle_data["cycle"],
        "actual_rul": y_actual,
        "random_forest_raw": rf_raw_predictions,
        "random_forest_clipped": rf_predictions,
        "xgboost_raw": xgb_raw_predictions,
        "xgboost_clipped": xgb_predictions,
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "model_comparison_predictions.csv",
        index=False,
    )

    # Save metrics.
    with open(
        OUTPUT_DIR / "model_comparison_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    create_comparison_chart(metrics)

    # Display results.
    print("\n" + "=" * 65)
    print("FIXED CYCLE 100 MODEL COMPARISON")
    print("=" * 65)

    comparison_df = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "NASA Score"],
        "Random Forest": [
            rf_metrics["mae"],
            rf_metrics["rmse"],
            rf_metrics["nasa_score"],
        ],
        "XGBoost": [
            xgb_metrics["mae"],
            xgb_metrics["rmse"],
            xgb_metrics["nasa_score"],
        ],
    })

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nNEGATIVE PREDICTIONS BEFORE CLIPPING")
    print(
        "Random Forest:",
        rf_metrics["negative_predictions_before_clipping"],
    )
    print(
        "XGBoost:",
        xgb_metrics["negative_predictions_before_clipping"],
    )

    print("\nSAVED OUTPUTS")
    print(OUTPUT_DIR)

    print("\nModel comparison completed successfully.")


if __name__ == "__main__":
    main()
