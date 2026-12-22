
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "paderborn_fault_diagnosis_random_forest"
)

RANDOM_STATE = 42
N_SPLITS = 3

CLASS_NAMES = {
    0: "healthy",
    1: "outer_race",
    2: "inner_race",
    3: "combined_inner_outer",
}

EXCLUDED_FEATURES = {
    "health_label",
    "class_label",
    "sample_count",
    "duration_seconds",
    "sampling_rate_hz",
}


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "bearing_id",
        "recording_id",
        "class_label",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Missing bearing IDs, recording IDs or labels.")

    # Automatically select numeric vibration features.
    feature_columns = [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in EXCLUDED_FEATURES
    ]

    if not feature_columns:
        raise ValueError("No numeric model features were found.")

    X = df[feature_columns].astype(float)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Features contain NaN or infinite values.")

    # Each bearing must have exactly one fault class.
    label_counts = df.groupby("bearing_id")["class_label"].nunique()

    if (label_counts != 1).any():
        raise ValueError("Inconsistent fault labels within bearings.")

    bearing_table = (
        df.groupby("bearing_id")
        .agg(class_label=("class_label", "first"))
        .reset_index()
    )

    bearing_ids = bearing_table["bearing_id"].to_numpy()
    bearing_labels = bearing_table["class_label"].to_numpy()

    expected_classes = set(CLASS_NAMES)
    observed_classes = set(np.unique(bearing_labels))

    if observed_classes != expected_classes:
        raise ValueError(
            f"Expected classes {expected_classes}, "
            f"found {observed_classes}"
        )

    print("RANDOM FOREST FAULT DIAGNOSIS")
    print("=" * 70)
    print(f"Recordings: {len(df)}")
    print(f"Independent bearings: {len(bearing_table)}")
    print(f"Numeric features: {len(feature_columns)}")
    print(f"Cross-validation folds: {N_SPLITS}")

    print("\nBearing-level class distribution:")
    print(
        bearing_table["class_label"]
        .map(CLASS_NAMES)
        .value_counts()
        .to_string()
    )

    print("\nFeatures:")
    print(", ".join(feature_columns))

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    recording_predictions = []
    bearing_predictions = []
    fold_metrics = []
    feature_importances = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(bearing_ids, bearing_labels),
        start=1,
    ):
        train_bearings = bearing_ids[train_idx]
        test_bearings = bearing_ids[test_idx]

        train_df = df[df["bearing_id"].isin(train_bearings)].copy()
        test_df = df[df["bearing_id"].isin(test_bearings)].copy()

        # Explicit leakage protection.
        if set(train_bearings) & set(test_bearings):
            raise AssertionError("Bearing leakage detected.")

        X_train = train_df[feature_columns].astype(float)
        y_train = train_df["class_label"].astype(int)

        X_test = test_df[feature_columns].astype(float)
        y_test = test_df["class_label"].astype(int)

        model = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)
        recording_predicted = model.predict(X_test)

        # Save recording-level out-of-fold predictions.
        recording_result = test_df[
            ["bearing_id", "recording_id", "class_label"]
        ].copy()

        recording_result = recording_result.rename(
            columns={"class_label": "actual_class"}
        )

        recording_result["predicted_class"] = recording_predicted
        recording_result["outer_fold"] = fold

        for position, class_id in enumerate(model.classes_):
            recording_result[f"probability_class_{class_id}"] = (
                probabilities[:, position]
            )

        recording_predictions.append(recording_result)

        # Aggregate recording probabilities into one prediction per bearing.
        probability_columns = [
            f"probability_class_{class_id}"
            for class_id in sorted(CLASS_NAMES)
        ]

        bearing_result = (
            recording_result.groupby("bearing_id")
            .agg(
                actual_class=("actual_class", "first"),
                **{
                    column: (column, "mean")
                    for column in probability_columns
                },
            )
            .reset_index()
        )

        bearing_result["predicted_class"] = (
            bearing_result[probability_columns]
            .to_numpy()
            .argmax(axis=1)
        )

        bearing_result["outer_fold"] = fold

        bearing_predictions.append(bearing_result)

        metrics = calculate_metrics(
            bearing_result["actual_class"],
            bearing_result["predicted_class"],
        )

        fold_metrics.append({
            "fold": fold,
            "training_bearings": len(train_bearings),
            "test_bearings": len(test_bearings),
            "training_recordings": len(train_df),
            "test_recordings": len(test_df),
            **metrics,
        })

        importance = pd.DataFrame({
            "feature": feature_columns,
            "importance": model.feature_importances_,
            "outer_fold": fold,
        })

        feature_importances.append(importance)

        print(f"\nFOLD {fold}/{N_SPLITS}")
        print(f"Training bearings: {len(train_bearings)}")
        print(f"Test bearings: {len(test_bearings)}")
        print(f"Training recordings: {len(train_df)}")
        print(f"Test recordings: {len(test_df)}")
        print(
            f"Bearing-level accuracy: {metrics['accuracy']:.4f}"
        )
        print(
            f"Bearing-level balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )
        print(f"Bearing-level macro F1: {metrics['macro_f1']:.4f}")

    recording_oof = pd.concat(
        recording_predictions,
        ignore_index=True,
    )

    bearing_oof = pd.concat(
        bearing_predictions,
        ignore_index=True,
    )

    fold_df = pd.DataFrame(fold_metrics)

    importance_df = pd.concat(
        feature_importances,
        ignore_index=True,
    )

    # Every independent bearing must be evaluated exactly once.
    if bearing_oof["bearing_id"].duplicated().any():
        raise AssertionError("A bearing was evaluated more than once.")

    if set(bearing_oof["bearing_id"]) != set(bearing_ids):
        raise AssertionError("Some bearings are missing from OOF results.")

    # Pooled metrics are calculated from the 32 independent bearings.
    pooled_metrics = calculate_metrics(
        bearing_oof["actual_class"],
        bearing_oof["predicted_class"],
    )

    pooled_confusion = confusion_matrix(
        bearing_oof["actual_class"],
        bearing_oof["predicted_class"],
        labels=[0, 1, 2, 3],
    )

    pooled_report = classification_report(
        bearing_oof["actual_class"],
        bearing_oof["predicted_class"],
        labels=[0, 1, 2, 3],
        target_names=[
            CLASS_NAMES[i] for i in range(4)
        ],
        output_dict=True,
        zero_division=0,
    )

    importance_summary = (
        importance_df.groupby("feature")["importance"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    recording_oof.to_csv(
        OUTPUT_DIR / "recording_oof_predictions.csv",
        index=False,
    )

    bearing_oof.to_csv(
        OUTPUT_DIR / "bearing_oof_predictions.csv",
        index=False,
    )

    fold_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    importance_summary.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    summary = {
        "experiment": "Paderborn Random Forest fault diagnosis",
        "recordings": int(len(df)),
        "independent_bearings": int(len(bearing_table)),
        "feature_count": int(len(feature_columns)),
        "features": feature_columns,
        "cross_validation": {
            "method": "StratifiedKFold on unique bearing IDs",
            "folds": N_SPLITS,
            "random_state": RANDOM_STATE,
        },
        "model": {
            "type": "RandomForestClassifier",
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 2,
            "class_weight": "balanced_subsample",
        },
        "evaluation_unit": "Bearing-level mean probability aggregation",
        "pooled_bearing_metrics": pooled_metrics,
        "confusion_matrix": pooled_confusion.tolist(),
        "classification_report": pooled_report,
        "limitations": [
            "Only three independent bearings belong to the combined fault class.",
            "The evaluation uses three-fold bearing-level cross-validation.",
            "Results are internal cross-validation, not external validation.",
            "Feature importance indicates model reliance, not causality.",
        ],
    }

    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("POOLED BEARING-LEVEL RESULTS")
    print("=" * 70)

    for name, value in pooled_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print("Rows = actual; columns = predicted")
    print(
        pd.DataFrame(
            pooled_confusion,
            index=[CLASS_NAMES[i] for i in range(4)],
            columns=[CLASS_NAMES[i] for i in range(4)],
        ).to_string()
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            bearing_oof["actual_class"],
            bearing_oof["predicted_class"],
            labels=[0, 1, 2, 3],
            target_names=[
                CLASS_NAMES[i] for i in range(4)
            ],
            zero_division=0,
        )
    )

    print("\nTOP 10 FEATURES")
    print(importance_summary.head(10).round(5).to_string(index=False))

    print("\nAll independent bearings evaluated exactly once.")
    print("Results saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
