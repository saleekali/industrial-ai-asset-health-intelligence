
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_fd001.joblib"

EXPERIMENT_DIR = (
    PROJECT_ROOT / "experiments" / "random_forest_fd001"
)

PREDICTIONS_PATH = EXPERIMENT_DIR / "validation_predictions.csv"
SPLIT_PATH = EXPERIMENT_DIR / "validation_engine_split.json"

EVALUATION_DIR = EXPERIMENT_DIR / "evaluation"

CUTOFF_FRACTION = 0.70


# ---------------------------------------------------------
# 2. NASA SCORING FUNCTION
# ---------------------------------------------------------

def nasa_scoring_function(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Calculate the asymmetric NASA C-MAPSS scoring function.

    Negative error: underprediction, penalty denominator 13.
    Positive error: overprediction, penalty denominator 10.

    Lower scores are better.
    """

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted arrays must have matching shapes.")

    if actual.size == 0:
        raise ValueError("Cannot calculate a score on empty arrays.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")

    errors = predicted - actual

    penalties = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0,
    )

    return float(np.sum(penalties))


# ---------------------------------------------------------
# 3. LOAD SAVED EXPERIMENT
# ---------------------------------------------------------

def load_experiment():
    required_files = [
        MODEL_PATH,
        PREDICTIONS_PATH,
        SPLIT_PATH,
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required experiment file not found: {path}"
            )

    model = joblib.load(MODEL_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    with SPLIT_PATH.open("r", encoding="utf-8") as file:
        split_information = json.load(file)

    required_columns = {
        "unit_number",
        "cycle",
        "actual_rul",
        "predicted_rul",
    }

    missing_columns = required_columns - set(predictions.columns)

    if missing_columns:
        raise ValueError(
            f"Prediction file is missing columns: {sorted(missing_columns)}"
        )

    if predictions.empty:
        raise ValueError("Validation predictions are empty.")

    numeric_columns = [
        "unit_number",
        "cycle",
        "actual_rul",
        "predicted_rul",
    ]

    for column in numeric_columns:
        predictions[column] = pd.to_numeric(
            predictions[column],
            errors="raise",
        )

    if not np.isfinite(
        predictions[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Prediction data contains non-finite values.")

    if predictions.duplicated(
        subset=["unit_number", "cycle"]
    ).any():
        raise ValueError("Duplicate engine-cycle prediction records found.")

    if (predictions["actual_rul"] < 0).any():
        raise ValueError("Actual RUL cannot be negative.")

    if (predictions["cycle"] < 1).any():
        raise ValueError("Cycle numbers must be positive.")

    return model, predictions, split_information


# ---------------------------------------------------------
# 4. GENERAL REGRESSION METRICS
# ---------------------------------------------------------

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "nasa_score": nasa_scoring_function(actual, predicted),
        "mean_nasa_score": float(
            nasa_scoring_function(actual, predicted) / len(actual)
        ),
        "number_of_predictions": int(len(actual)),
    }


# ---------------------------------------------------------
# 5. SELECT ONE CENSORED OBSERVATION PER ENGINE
# ---------------------------------------------------------

def create_censored_engine_evaluation(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select one observation per validation engine.

    The selected cycle is approximately 70% of the
    engine's observed lifetime.

    Because validation engines are held out completely
    from model training, these are independent engine
    predictions.

    This is a controlled validation simulation, not
    the official NASA test benchmark.
    """

    selected_rows = []

    for engine_id, engine_data in predictions.groupby(
        "unit_number",
        sort=True,
    ):
        engine_data = engine_data.sort_values("cycle")

        maximum_cycle = int(engine_data["cycle"].max())

        cutoff_cycle = int(
            np.floor(maximum_cycle * CUTOFF_FRACTION)
        )

        cutoff_cycle = max(1, cutoff_cycle)

        eligible_rows = engine_data[
            engine_data["cycle"] <= cutoff_cycle
        ]

        if eligible_rows.empty:
            raise ValueError(
                f"No eligible cutoff observation for engine {engine_id}."
            )

        selected = eligible_rows.iloc[-1].copy()

        if selected["actual_rul"] <= 0:
            raise ValueError(
                f"Engine {engine_id} has no positive RUL at its cutoff."
            )

        selected_rows.append(selected)

    result = pd.DataFrame(selected_rows).reset_index(drop=True)

    if result["unit_number"].nunique() != len(result):
        raise RuntimeError(
            "Censored evaluation must contain exactly one row per engine."
        )

    return result


# ---------------------------------------------------------
# 6. CREATE VISUALISATIONS
# ---------------------------------------------------------

def plot_actual_vs_predicted(
    actual: np.ndarray,
    predicted: np.ndarray,
    output_path: Path,
    title: str,
) -> None:

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        actual,
        predicted,
        alpha=0.25,
        s=18,
    )

    lower = min(float(np.min(actual)), float(np.min(predicted)))
    upper = max(float(np.max(actual)), float(np.max(predicted)))

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        linewidth=2,
        label="Perfect prediction",
    )

    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_residual_distribution(
    residuals: np.ndarray,
    output_path: Path,
) -> None:

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(
        residuals,
        bins=35,
        edgecolor="black",
        alpha=0.8,
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=2,
        label="Zero error",
    )

    ax.set_xlabel("Prediction error (predicted RUL - actual RUL)")
    ax.set_ylabel("Frequency")
    ax.set_title("Random Forest Validation Residual Distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    model,
    feature_names: list[str],
    output_path: Path,
) -> pd.DataFrame:

    forest = model.named_steps["random_forest"]

    if len(feature_names) != len(forest.feature_importances_):
        raise ValueError(
            "Feature names do not match model feature importance values."
        )

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": forest.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    top_features = importance.head(20).sort_values(
        "importance",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        top_features["feature"],
        top_features["importance"],
    )

    ax.set_xlabel("Feature importance")
    ax.set_ylabel("Feature")
    ax.set_title("Top 20 Random Forest Features")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return importance


# ---------------------------------------------------------
# 7. SAVE EVALUATION OUTPUTS
# ---------------------------------------------------------

def save_evaluation(
    all_predictions: pd.DataFrame,
    censored_predictions: pd.DataFrame,
    all_metrics: dict,
    censored_metrics: dict,
    importance: pd.DataFrame,
    split_information: dict,
) -> None:

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    all_predictions.to_csv(
        EVALUATION_DIR / "all_validation_predictions.csv",
        index=False,
    )

    censored_predictions.to_csv(
        EVALUATION_DIR / "censored_engine_predictions.csv",
        index=False,
    )

    importance.to_csv(
        EVALUATION_DIR / "feature_importance.csv",
        index=False,
    )

    report = {
        "model": "Random Forest Regressor",
        "dataset": "NASA C-MAPSS FD001",
        "validation_method": "Engine-wise holdout",
        "validation_engines": len(
            split_information["validation_engine_ids"]
        ),
        "cycle_level_metrics": all_metrics,
        "censored_engine_level_metrics": censored_metrics,
        "censored_observation_fraction": CUTOFF_FRACTION,
        "censored_evaluation_description": (
            "One observation per held-out validation engine, "
            "selected at approximately 70% of its observed "
            "training trajectory. This is a controlled "
            "validation simulation, not the official NASA test score."
        ),
        "official_nasa_test_evaluated": False,
    }

    with (
        EVALUATION_DIR / "evaluation_report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)


# ---------------------------------------------------------
# 8. MAIN EVALUATION WORKFLOW
# ---------------------------------------------------------

def main() -> None:

    print("=" * 65)
    print("INDUSTRIAL AI - RANDOM FOREST MODEL EVALUATION")
    print("NASA C-MAPSS FD001")
    print("=" * 65)

    print("\n[1/6] Loading saved model and predictions...")

    model, predictions, split_information = load_experiment()

    feature_names = split_information["features"]

    print(f"Validation observations: {len(predictions):,}")
    print(f"Validation engines: {predictions['unit_number'].nunique()}")
    print(f"Model features: {len(feature_names)}")

    print("\n[2/6] Calculating cycle-level metrics...")

    all_metrics = calculate_metrics(
        predictions["actual_rul"].to_numpy(),
        predictions["predicted_rul"].to_numpy(),
    )

    print(f"Cycle-level MAE: {all_metrics['mae']:.4f}")
    print(f"Cycle-level RMSE: {all_metrics['rmse']:.4f}")
    print(f"Cycle-level NASA score: {all_metrics['nasa_score']:.4f}")

    print("\n[3/6] Creating censored engine-level evaluation...")

    censored = create_censored_engine_evaluation(predictions)

    censored_metrics = calculate_metrics(
        censored["actual_rul"].to_numpy(),
        censored["predicted_rul"].to_numpy(),
    )

    censored["prediction_error"] = (
        censored["predicted_rul"] - censored["actual_rul"]
    )

    print(f"Censored validation engines: {len(censored)}")
    print(f"Engine-level MAE: {censored_metrics['mae']:.4f}")
    print(f"Engine-level RMSE: {censored_metrics['rmse']:.4f}")
    print(f"Engine-level NASA score: {censored_metrics['nasa_score']:.4f}")

    print("\n[4/6] Generating evaluation visualisations...")

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    plot_actual_vs_predicted(
        predictions["actual_rul"].to_numpy(),
        predictions["predicted_rul"].to_numpy(),
        EVALUATION_DIR / "cycle_level_actual_vs_predicted.png",
        "Cycle-Level Actual vs Predicted RUL",
    )

    plot_actual_vs_predicted(
        censored["actual_rul"].to_numpy(),
        censored["predicted_rul"].to_numpy(),
        EVALUATION_DIR / "censored_engine_actual_vs_predicted.png",
        "Censored Engine-Level Actual vs Predicted RUL",
    )

    plot_residual_distribution(
        predictions["prediction_error"].to_numpy(),
        EVALUATION_DIR / "cycle_level_residual_distribution.png",
    )

    importance = plot_feature_importance(
        model,
        feature_names,
        EVALUATION_DIR / "top_20_feature_importance.png",
    )

    print("Four evaluation plots generated.")

    print("\n[5/6] Saving evaluation results...")

    save_evaluation(
        all_predictions=predictions,
        censored_predictions=censored,
        all_metrics=all_metrics,
        censored_metrics=censored_metrics,
        importance=importance,
        split_information=split_information,
    )

    print("\n[6/6] Evaluation completed.")

    print("\nTop 10 features:")
    print(importance.head(10).to_string(index=False))

    print("\nSaved evaluation folder:")
    print(EVALUATION_DIR.relative_to(PROJECT_ROOT))

    print("\n" + "=" * 65)
    print("RANDOM FOREST EVALUATION COMPLETED")
    print("=" * 65)

    print(
        "\nImportant: The censored engine-level score is a "
        "controlled validation result, not the official "
        "NASA C-MAPSS test benchmark."
    )


if __name__ == "__main__":
    main()
