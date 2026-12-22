
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "paderborn_bearing_level_features.csv"
)

PREDICTION_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "paderborn_model_comparison"
    / "all_bearing_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "paderborn_shared_error_investigation"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "research"

FEATURES = [
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "dominant_frequency_hz",
    "spectral_entropy",
]

MODEL_PREDICTIONS = [
    "random_forest_prediction",
    "xgboost_prediction",
    "cnn_prediction",
]

CLASS_NAMES = {
    0: "healthy",
    1: "outer_race",
    2: "inner_race",
    3: "combined_inner_outer",
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_csv(FEATURE_PATH)
    predictions_df = pd.read_csv(PREDICTION_PATH)

    required_features = {
        "bearing_id",
        "health_label",
        "fault_location",
        "operating_condition",
        *FEATURES,
    }

    missing = required_features - set(features_df.columns)

    if missing:
        raise ValueError(f"Feature table is missing columns: {missing}")

    required_predictions = {
        "bearing_id",
        "actual_class",
        *MODEL_PREDICTIONS,
    }

    missing = required_predictions - set(predictions_df.columns)

    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing}")

    if predictions_df["bearing_id"].duplicated().any():
        raise ValueError("Duplicate bearing IDs in prediction table.")

    if features_df.duplicated(
        ["bearing_id", "operating_condition"]
    ).any():
        raise ValueError("Duplicate bearing-condition observations.")

    # Identify bearings misclassified by every model.
    all_wrong = predictions_df[
        predictions_df.apply(
            lambda row: all(
                row[column] != row["actual_class"]
                for column in MODEL_PREDICTIONS
            ),
            axis=1,
        )
    ].copy()

    failed_bearings = sorted(all_wrong["bearing_id"].tolist())

    if len(failed_bearings) != 7:
        raise ValueError(
            f"Expected 7 shared-error bearings, found {len(failed_bearings)}: "
            f"{failed_bearings}"
        )

    healthy_df = features_df[features_df["health_label"] == 0].copy()

    if healthy_df["bearing_id"].nunique() != 6:
        raise ValueError("Expected six healthy reference bearings.")

    detailed_rows = []

    for bearing_id in failed_bearings:
        target_df = features_df[
            features_df["bearing_id"] == bearing_id
        ]

        if target_df.empty:
            raise ValueError(f"No feature rows found for {bearing_id}.")

        for _, target in target_df.iterrows():
            condition = target["operating_condition"]

            healthy_condition = healthy_df[
                healthy_df["operating_condition"] == condition
            ]

            if len(healthy_condition) != 6:
                raise ValueError(
                    f"Expected 6 healthy references for {condition}; "
                    f"found {len(healthy_condition)}."
                )

            for feature in FEATURES:
                reference = healthy_condition[feature]

                healthy_mean = reference.mean()
                healthy_std = reference.std(ddof=1)
                healthy_median = reference.median()

                if pd.isna(healthy_std) or healthy_std == 0:
                    standardized_difference = float("nan")
                else:
                    standardized_difference = (
                        target[feature] - healthy_mean
                    ) / healthy_std

                detailed_rows.append({
                    "bearing_id": bearing_id,
                    "actual_fault": target["fault_location"],
                    "operating_condition": condition,
                    "feature": feature,
                    "bearing_value": target[feature],
                    "healthy_mean": healthy_mean,
                    "healthy_median": healthy_median,
                    "healthy_std": healthy_std,
                    "standardized_difference": standardized_difference,
                    "absolute_standardized_difference": abs(
                        standardized_difference
                    ),
                })

    detailed_df = pd.DataFrame(detailed_rows)

    # Summarise the typical feature deviation across four conditions.
    summary_df = (
        detailed_df.groupby(
            ["bearing_id", "actual_fault", "feature"],
            as_index=False,
        )
        .agg(
            median_absolute_difference=(
                "absolute_standardized_difference",
                "median",
            ),
            maximum_absolute_difference=(
                "absolute_standardized_difference",
                "max",
            ),
            mean_signed_difference=(
                "standardized_difference",
                "mean",
            ),
        )
    )

    summary_df = summary_df.sort_values(
        ["bearing_id", "median_absolute_difference"],
        ascending=[True, False],
    )

    # Include the model predictions for reference.
    prediction_columns = [
        "bearing_id",
        "actual_class",
        *MODEL_PREDICTIONS,
    ]

    prediction_summary = all_wrong[prediction_columns].copy()

    prediction_summary["actual_fault"] = (
        prediction_summary["actual_class"].map(CLASS_NAMES)
    )

    detailed_df.to_csv(
        OUTPUT_DIR / "shared_error_feature_comparison.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "shared_error_feature_summary.csv",
        index=False,
    )

    prediction_summary.to_csv(
        OUTPUT_DIR / "shared_error_model_predictions.csv",
        index=False,
    )

    # Generate a concise research note.
    lines = [
        "# Investigation of Bearings Misclassified by All Three Models",
        "",
        "## Objective",
        "",
        "Investigate the vibration-feature characteristics of the seven "
        "bearings misclassified by Random Forest, XGBoost and 1D CNN.",
        "",
        "## Method",
        "",
        "- Used the existing bearing-level feature table.",
        "- Compared each failed bearing against the six healthy bearings.",
        "- Comparisons were performed separately for each operating condition.",
        "- Calculated standardized differences using the healthy group mean "
        "and sample standard deviation.",
        "- Summarised absolute differences across the four conditions.",
        "",
        "## Shared-error bearings",
        "",
        "| Bearing | Actual fault | RF prediction | XGBoost prediction | CNN prediction |",
        "|---|---|---:|---:|---:|",
    ]

    for _, row in prediction_summary.iterrows():
        lines.append(
            f"| {row['bearing_id']} | {row['actual_fault']} "
            f"| {int(row['random_forest_prediction'])} "
            f"| {int(row['xgboost_prediction'])} "
            f"| {int(row['cnn_prediction'])} |"
        )

    lines.extend([
        "",
        "## Most distinctive features",
        "",
    ])

    for bearing_id in failed_bearings:
        bearing_summary = summary_df[
            summary_df["bearing_id"] == bearing_id
        ].head(3)

        lines.append(f"### {bearing_id}")

        for _, row in bearing_summary.iterrows():
            lines.append(
                f"- {row['feature']}: median absolute standardized "
                f"difference = "
                f"{row['median_absolute_difference']:.3f}; "
                f"mean signed difference = "
                f"{row['mean_signed_difference']:.3f}."
            )

        lines.append("")

    lines.extend([
        "## Interpretation limitations",
        "",
        "- The six healthy bearings form a small reference group.",
        "- Standardized differences are descriptive, not hypothesis tests.",
        "- Repeated operating-condition observations from the same bearing "
        "are not independent bearings.",
        "- Feature deviations do not establish the physical cause of a "
        "classification error.",
        "- The shared errors may reflect overlapping feature distributions, "
        "but this analysis alone cannot prove that explanation.",
        "- No model was retrained or modified in this investigation.",
        "",
        "## Output files",
        "",
        "- `shared_error_feature_comparison.csv`: detailed condition-level "
        "feature comparisons.",
        "- `shared_error_feature_summary.csv`: feature deviations summarised "
        "across conditions.",
        "- `shared_error_model_predictions.csv`: the seven shared model errors.",
        "",
    ])

    report_path = (
        REPORT_DIR / "paderborn_shared_error_investigation.md"
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nSHARED-ERROR INVESTIGATION")
    print("=" * 75)

    print("\nBearings misclassified by all three models:")
    print(", ".join(failed_bearings))

    print("\nModel predictions:")
    print(prediction_summary.to_string(index=False))

    print("\nTop three feature deviations per bearing:")
    for bearing_id in failed_bearings:
        print(f"\n{bearing_id}")

        display = summary_df[
            summary_df["bearing_id"] == bearing_id
        ].head(3)

        print(
            display[
                [
                    "feature",
                    "median_absolute_difference",
                    "mean_signed_difference",
                ]
            ].round(3).to_string(index=False)
        )

    print("\nSaved detailed comparisons to:", OUTPUT_DIR)
    print("Saved research note to:", report_path)


if __name__ == "__main__":
    main()
