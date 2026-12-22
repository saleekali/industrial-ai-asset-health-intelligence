
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS = {
    "random_forest": "paderborn_fault_diagnosis_random_forest",
    "xgboost": "paderborn_fault_diagnosis_xgboost",
    "cnn": "paderborn_fault_diagnosis_1d_cnn",
}

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "paderborn_model_comparison"

CLASS_NAMES = {
    0: "healthy",
    1: "outer_race",
    2: "inner_race",
    3: "combined_inner_outer",
}


def load_predictions(model_name, folder):
    path = (
        PROJECT_ROOT
        / "experiments"
        / folder
        / "bearing_oof_predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {"bearing_id", "actual_class", "predicted_class"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{model_name} missing columns: {missing}")

    if df["bearing_id"].duplicated().any():
        raise ValueError(f"{model_name} has duplicate bearing predictions.")

    return df[
        ["bearing_id", "actual_class", "predicted_class"]
    ].rename(columns={
        "actual_class": f"{model_name}_actual",
        "predicted_class": f"{model_name}_prediction",
    })


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    merged = None

    for model_name, folder in EXPERIMENTS.items():
        predictions = load_predictions(model_name, folder)

        if merged is None:
            merged = predictions
        else:
            merged = merged.merge(
                predictions,
                on="bearing_id",
                how="inner",
                validate="one_to_one",
            )

    if len(merged) != 32:
        raise ValueError(f"Expected 32 common bearings, found {len(merged)}.")

    actual_columns = [
        f"{name}_actual" for name in EXPERIMENTS
    ]

    # Verify that all models use identical actual labels.
    if not (
        merged[actual_columns]
        .nunique(axis=1)
        .eq(1)
        .all()
    ):
        raise ValueError("Actual labels differ between model predictions.")

    merged["actual_class"] = merged[actual_columns[0]].astype(int)
    merged.drop(columns=actual_columns, inplace=True)

    prediction_columns = [
        f"{name}_prediction" for name in EXPERIMENTS
    ]

    for column in prediction_columns:
        merged[column] = merged[column].astype(int)

    merged["actual_name"] = merged["actual_class"].map(CLASS_NAMES)

    for model_name in EXPERIMENTS:
        prediction_column = f"{model_name}_prediction"

        merged[f"{model_name}_correct"] = (
            merged[prediction_column] == merged["actual_class"]
        )

        merged[f"{model_name}_predicted_name"] = (
            merged[prediction_column].map(CLASS_NAMES)
        )

    correctness_columns = [
        f"{name}_correct" for name in EXPERIMENTS
    ]

    merged["all_models_correct"] = (
        merged[correctness_columns].all(axis=1)
    )

    merged["all_models_wrong"] = (
        ~merged[correctness_columns].any(axis=1)
    )

    merged["models_correct_count"] = (
        merged[correctness_columns].sum(axis=1)
    )

    summary_rows = []

    for model_name in EXPERIMENTS:
        correct_column = f"{model_name}_correct"

        summary_rows.append({
            "model": model_name,
            "correct_bearings": int(merged[correct_column].sum()),
            "incorrect_bearings": int((~merged[correct_column]).sum()),
            "accuracy": float(merged[correct_column].mean()),
        })

    summary_df = pd.DataFrame(summary_rows)

    class_rows = []

    for class_id, class_name in CLASS_NAMES.items():
        class_data = merged[merged["actual_class"] == class_id]

        row = {
            "actual_class": class_name,
            "bearing_count": len(class_data),
        }

        for model_name in EXPERIMENTS:
            row[f"{model_name}_recall"] = float(
                (
                    class_data[f"{model_name}_prediction"] == class_id
                ).mean()
            )

        class_rows.append(row)

    class_df = pd.DataFrame(class_rows)

    merged["distinct_predictions"] = merged[
        prediction_columns
    ].nunique(axis=1)

    disagreements = merged[
        merged["distinct_predictions"] > 1
    ].copy()

    merged.to_csv(
        OUTPUT_DIR / "all_bearing_predictions.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "model_accuracy_comparison.csv",
        index=False,
    )

    class_df.to_csv(
        OUTPUT_DIR / "per_class_recall_comparison.csv",
        index=False,
    )

    disagreements.to_csv(
        OUTPUT_DIR / "model_disagreements.csv",
        index=False,
    )

    print("\nTHREE-MODEL COMPARISON")
    print("=" * 75)

    print("\nOVERALL ACCURACY")
    print(summary_df.round(4).to_string(index=False))

    print("\nPER-CLASS RECALL")
    print(class_df.round(4).to_string(index=False))

    print("\nBEARINGS CORRECTLY CLASSIFIED BY ALL THREE")
    print(
        merged.loc[
            merged["all_models_correct"],
            ["bearing_id", "actual_name"],
        ].to_string(index=False)
    )

    print("\nBEARINGS MISCLASSIFIED BY ALL THREE")
    print(
        merged.loc[
            merged["all_models_wrong"],
            ["bearing_id", "actual_name", *prediction_columns],
        ].to_string(index=False)
    )

    print("\nMODEL DISAGREEMENTS")
    print(
        disagreements[
            ["bearing_id", "actual_name", *prediction_columns,
             *correctness_columns]
        ].to_string(index=False)
    )

    print("\nAll three models evaluated on the same bearings:", len(merged))
    print("Saved results to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
