
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import joblib

from sklearn.model_selection import GroupShuffleSplit

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_fd001.joblib"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "random_forest_fd001"
    / "shap"
)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
EXPLANATION_CYCLE = 100
MAX_DISPLAY = 15


def load_validation_data():
    """Rebuild the original engine-wise validation split."""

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

    validation_data = training_dataset.iloc[
        validation_indices
    ].copy()

    cycle_data = validation_data[
        validation_data["cycle"] == EXPLANATION_CYCLE
    ].copy()

    if cycle_data.empty:
        raise ValueError(
            f"No validation engines have cycle "
            f"{EXPLANATION_CYCLE}."
        )

    if cycle_data["unit_number"].nunique() != 20:
        raise ValueError(
            "Expected 20 validation engines at cycle 100. "
            f"Found {cycle_data['unit_number'].nunique()}."
        )

    return cycle_data, feature_columns


def calculate_shap_values(model, X, feature_names):
    """Calculate SHAP values using the fitted Random Forest."""

    imputer = model.named_steps["imputer"]
    forest = model.named_steps["random_forest"]

    X_imputed = imputer.transform(X)

    explainer = shap.TreeExplainer(forest)

    shap_values = explainer.shap_values(X_imputed)

    base_value = np.asarray(explainer.expected_value).squeeze()

    if np.ndim(base_value) != 0:
        raise ValueError(
            "Unexpected SHAP base value shape for regression."
        )

    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(X_imputed), float(base_value)),
        data=X_imputed,
        feature_names=feature_names,
    )

    return explanation, X_imputed


def save_global_explanations(explanation, feature_names):
    """Save global SHAP plots and feature importance."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mean_absolute_shap = np.abs(
        explanation.values
    ).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": mean_absolute_shap,
    })

    importance_df = importance_df.sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    importance_df.to_csv(
        OUTPUT_DIR / "global_shap_importance.csv",
        index=False,
    )

    # Global SHAP summary plot
    plt.figure(figsize=(12, 9))

    shap.summary_plot(
        explanation.values,
        explanation.data,
        feature_names=feature_names,
        max_display=MAX_DISPLAY,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Global SHAP bar plot
    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        explanation.values,
        explanation.data,
        feature_names=feature_names,
        plot_type="bar",
        max_display=MAX_DISPLAY,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_global_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    return importance_df


def save_individual_explanation(
    explanation,
    cycle_data,
    feature_names,
):
    """Generate a waterfall plot for one validation engine."""

    selected_position = 0

    engine_id = int(
        cycle_data.iloc[selected_position]["unit_number"]
    )

    individual_explanation = explanation[selected_position]

    plt.figure(figsize=(12, 8))

    shap.plots.waterfall(
        individual_explanation,
        max_display=MAX_DISPLAY,
        show=False,
    )

    plt.title(
        f"SHAP Explanation - Engine {engine_id}, "
        f"Cycle {EXPLANATION_CYCLE}"
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"shap_waterfall_engine_{engine_id}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    return engine_id


def main():
    print("=" * 65)
    print("RANDOM FOREST - SHAP EXPLAINABILITY")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    print("\nLoading trained Random Forest model...")

    model = joblib.load(MODEL_PATH)

    print("Loading validation data...")

    cycle_data, feature_columns = load_validation_data()

    X_validation = cycle_data[feature_columns]

    print(f"Validation engines: {len(cycle_data)}")
    print(f"Features: {len(feature_columns)}")
    print(f"Explanation cycle: {EXPLANATION_CYCLE}")

    print("\nCalculating SHAP values...")

    explanation, X_imputed = calculate_shap_values(
        model,
        X_validation,
        feature_columns,
    )

    # Verify SHAP additivity against pipeline predictions.
    actual_predictions = model.predict(X_validation)

    shap_predictions = (
        explanation.base_values
        + explanation.values.sum(axis=1)
    )

    max_difference = np.max(
        np.abs(actual_predictions - shap_predictions)
    )

    print(
        f"Maximum SHAP reconstruction difference: "
        f"{max_difference:.10f}"
    )

    if max_difference > 1e-4:
        raise RuntimeError(
            "SHAP reconstruction check failed. "
            "Investigate the model and SHAP outputs."
        )

    print("\nGenerating global SHAP explanations...")

    importance_df = save_global_explanations(
        explanation,
        feature_columns,
    )

    print("\nGenerating individual engine explanation...")

    engine_id = save_individual_explanation(
        explanation,
        cycle_data,
        feature_columns,
    )

    print("\nTOP 15 FEATURES BY MEAN ABSOLUTE SHAP VALUE")

    print(
        importance_df.head(15).to_string(index=False)
    )

    print("\nEXPLANATION SUMMARY")
    print(f"Explained engine: {engine_id}")
    print(f"Explained cycle: {EXPLANATION_CYCLE}")
    print(f"Explained engines: {len(cycle_data)}")
    print(f"Features analysed: {len(feature_columns)}")

    print("\nSaved outputs:")
    print(OUTPUT_DIR)

    print("\nSHAP explainability completed successfully.")


if __name__ == "__main__":
    main()
