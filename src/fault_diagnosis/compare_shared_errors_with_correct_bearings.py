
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
    / "paderborn_matched_fault_comparison"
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

MODEL_COLUMNS = [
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

    features = pd.read_csv(FEATURE_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    # Validate inputs.
    required_features = {
        "bearing_id",
        "health_label",
        "fault_location",
        "operating_condition",
        *FEATURES,
    }

    required_predictions = {
        "bearing_id",
        "actual_class",
        *MODEL_COLUMNS,
    }

    if missing := required_features - set(features.columns):
        raise ValueError(f"Missing feature columns: {missing}")

    if missing := required_predictions - set(predictions.columns):
        raise ValueError(f"Missing prediction columns: {missing}")

    if predictions["bearing_id"].duplicated().any():
        raise ValueError("Duplicate bearing IDs in prediction data.")

    if features.duplicated(
        ["bearing_id", "operating_condition"]
    ).any():
        raise ValueError("Duplicate bearing-condition rows.")

    # Calculate how many models correctly classified each bearing.
    predictions = predictions.copy()

    predictions["correct_model_count"] = sum(
        predictions[column] == predictions["actual_class"]
        for column in MODEL_COLUMNS
    )

    predictions["actual_fault"] = (
        predictions["actual_class"].map(CLASS_NAMES)
    )

    # Difficult group: all three models were wrong.
    predictions["comparison_group"] = "at_least_one_model_correct"

    predictions.loc[
        predictions["correct_model_count"] == 0,
        "comparison_group",
    ] = "all_three_models_wrong"

    # Every bearing must belong to exactly one group.
    failed = predictions[
        predictions["comparison_group"] == "all_three_models_wrong"
    ].copy()

    controls = predictions[
        predictions["comparison_group"] == "at_least_one_model_correct"
    ].copy()

    print("\nBEARING GROUPS")
    print("=" * 75)

    for class_id, class_name in CLASS_NAMES.items():
        failed_ids = sorted(
            failed.loc[
                failed["actual_class"] == class_id,
                "bearing_id",
            ].tolist()
        )

        control_ids = sorted(
            controls.loc[
                controls["actual_class"] == class_id,
                "bearing_id",
            ].tolist()
        )

        print(f"\n{class_name}")
        print("Difficult bearings:", failed_ids)
        print("Comparison bearings:", control_ids)

        if not control_ids:
            print("WARNING: No comparison bearings for this class.")

    # Attach the model grouping to the bearing-condition features.
    group_columns = [
        "bearing_id",
        "actual_class",
        "actual_fault",
        "correct_model_count",
        "comparison_group",
    ]

    combined = features.merge(
        predictions[group_columns],
        on="bearing_id",
        how="inner",
        validate="many_to_one",
    )

    if len(combined) != len(features):
        raise ValueError(
            "Some feature rows did not match a model prediction."
        )

    # Save the full matched dataset.
    combined.to_csv(
        OUTPUT_DIR / "matched_fault_bearing_features.csv",
        index=False,
    )

    # Calculate class- and condition-specific median differences.
    summary_rows = []

    for class_id, class_name in CLASS_NAMES.items():
        class_data = combined[
            combined["actual_class"] == class_id
        ]

        difficult_data = class_data[
            class_data["comparison_group"] == "all_three_models_wrong"
        ]

        control_data = class_data[
            class_data["comparison_group"]
            == "at_least_one_model_correct"
        ]

        if difficult_data.empty or control_data.empty:
            continue

        for condition in sorted(
            combined["operating_condition"].unique()
        ):
            difficult_condition = difficult_data[
                difficult_data["operating_condition"] == condition
            ]

            control_condition = control_data[
                control_data["operating_condition"] == condition
            ]

            if difficult_condition.empty or control_condition.empty:
                continue

            for feature in FEATURES:
                difficult_median = difficult_condition[feature].median()
                control_median = control_condition[feature].median()

                summary_rows.append({
                    "actual_class": class_name,
                    "operating_condition": condition,
                    "feature": feature,
                    "difficult_bearing_count": (
                        difficult_condition["bearing_id"].nunique()
                    ),
                    "comparison_bearing_count": (
                        control_condition["bearing_id"].nunique()
                    ),
                    "difficult_bearing_ids": ", ".join(
                        sorted(difficult_condition["bearing_id"].unique())
                    ),
                    "comparison_bearing_ids": ", ".join(
                        sorted(control_condition["bearing_id"].unique())
                    ),
                    "difficult_group_median": difficult_median,
                    "comparison_group_median": control_median,
                    "median_difference": (
                        difficult_median - control_median
                    ),
                })

    summary = pd.DataFrame(summary_rows)

    if summary.empty:
        raise ValueError("No matched fault comparisons could be calculated.")

    summary.to_csv(
        OUTPUT_DIR / "matched_fault_feature_differences.csv",
        index=False,
    )

    # Bearing-level group membership and predictions.
    predictions.to_csv(
        OUTPUT_DIR / "bearing_group_membership.csv",
        index=False,
    )

    # Create a Markdown report.
    lines = [
        "# Matched Fault Comparison: Difficult vs Correctly Classified Bearings",
        "",
        "## Objective",
        "",
        "Compare bearings misclassified by all three models with bearings "
        "of the same actual fault class for which at least one model "
        "produced the correct classification.",
        "",
        "## Method",
        "",
        "- Used bearing-level features across four operating conditions.",
        "- Difficult group: all three models were incorrect.",
        "- Comparison group: at least one of the three models was correct.",
        "- Comparisons were performed within actual fault class and "
        "operating condition.",
        "- Reported group medians and their difference "
        "(difficult minus comparison).",
        "",
        "## Group membership",
        "",
        "| Actual class | Difficult bearings | Comparison bearings |",
        "|---|---:|---:|",
    ]

    for class_id, class_name in CLASS_NAMES.items():
        failed_ids = sorted(
            failed.loc[
                failed["actual_class"] == class_id,
                "bearing_id",
            ].tolist()
        )

        control_ids = sorted(
            controls.loc[
                controls["actual_class"] == class_id,
                "bearing_id",
            ].tolist()
        )

        lines.append(
            f"| {class_name} | {len(failed_ids)} "
            f"| {len(control_ids)} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "A positive median difference means the difficult group has a "
        "higher median feature value than the comparison group. A negative "
        "difference means it has a lower median.",
        "",
        "These differences are descriptive, not statistical significance "
        "tests. The groups are small, particularly for combined faults. "
        "Bearings, rather than individual recordings, are the independent "
        "comparison units.",
        "",
        "The comparison group includes bearings correctly classified by "
        "at least one model; it does not mean all three models agreed.",
        "",
        "## Output files",
        "",
        "- `matched_fault_bearing_features.csv`: bearing-level feature data "
        "with group membership.",
        "- `matched_fault_feature_differences.csv`: class- and "
        "condition-specific median comparisons.",
        "- `bearing_group_membership.csv`: model predictions and group labels.",
        "",
        "No models were retrained or modified.",
    ])

    report_path = (
        REPORT_DIR / "paderborn_matched_fault_comparison.md"
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # Display useful summaries.
    print("\nMATCHED FAULT COMPARISON")
    print("=" * 75)

    print("\nGroup sizes:")
    print(
        predictions.groupby(
            ["actual_fault", "comparison_group"]
        )["bearing_id"]
        .nunique()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nMedian feature differences by class and condition:")
    print(
        summary[
            [
                "actual_class",
                "operating_condition",
                "feature",
                "difficult_group_median",
                "comparison_group_median",
                "median_difference",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nSaved results to:", OUTPUT_DIR)
    print("Saved report to:", report_path)


if __name__ == "__main__":
    main()
