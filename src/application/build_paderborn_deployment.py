
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_all_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "deployment"
    / "paderborn"
)

RANDOM_STATE = 42

ANOMALY_FEATURES = [
    "signal_mean",
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "peak_amplitude",
]

NU_VALUES = [0.01, 0.03, 0.05, 0.10, 0.15]

CLASS_NAMES = {
    0: "healthy",
    1: "outer_race",
    2: "inner_race",
    3: "combined_inner_outer",
}

EXCLUDED_FAULT_FEATURES = {
    "health_label",
    "class_label",
    "sample_count",
    "duration_seconds",
    "sampling_rate_hz",
}


# ---------------------------------------------------------
# ANOMALY DETECTION: CROSS-VALIDATION
# ---------------------------------------------------------

def score_anomaly_validation(train_df, validation_df, nu):
    """Fit on healthy training recordings and score validation bearings."""

    healthy_train = train_df[
        train_df["health_label"] == 0
    ]

    if healthy_train.empty:
        raise ValueError("No healthy training recordings in this fold.")

    scaler = RobustScaler()

    X_train = scaler.fit_transform(
        healthy_train[ANOMALY_FEATURES].to_numpy(dtype=float)
    )

    X_validation = scaler.transform(
        validation_df[ANOMALY_FEATURES].to_numpy(dtype=float)
    )

    model = OneClassSVM(
        kernel="rbf",
        nu=nu,
        gamma="scale",
    )

    model.fit(X_train)

    scores = -model.decision_function(X_validation)

    results = validation_df[
        ["bearing_id", "health_label"]
    ].copy()

    results["anomaly_score"] = scores

    return (
        results.groupby("bearing_id")
        .agg(
            actual_label=("health_label", "first"),
            anomaly_score=("anomaly_score", "median"),
        )
        .reset_index()
    )


def evaluate_anomaly(results):
    y_true = results["actual_label"].to_numpy()
    scores = results["anomaly_score"].to_numpy()
    y_pred = (scores > 0).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def build_anomaly_model(df):
    print("\n" + "=" * 70)
    print("BUILDING ANOMALY DETECTION MODEL")
    print("=" * 70)

    bearing_table = (
        df.groupby("bearing_id")
        .agg(health_label=("health_label", "first"))
        .reset_index()
    )

    bearing_ids = bearing_table["bearing_id"].to_numpy()
    labels = bearing_table["health_label"].to_numpy()

    splitter = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    cv_results = []

    for nu in NU_VALUES:
        fold_metrics = []

        for train_idx, validation_idx in splitter.split(
            bearing_ids, labels
        ):
            train_ids = bearing_ids[train_idx]
            validation_ids = bearing_ids[validation_idx]

            train_df = df[
                df["bearing_id"].isin(train_ids)
            ]

            validation_df = df[
                df["bearing_id"].isin(validation_ids)
            ]

            predictions = score_anomaly_validation(
                train_df,
                validation_df,
                nu,
            )

            fold_metrics.append(
                evaluate_anomaly(predictions)
            )

        mean_balanced_accuracy = float(
            np.mean([
                item["balanced_accuracy"]
                for item in fold_metrics
            ])
        )

        mean_roc_auc = float(
            np.mean([
                item["roc_auc"]
                for item in fold_metrics
            ])
        )

        cv_results.append({
            "nu": nu,
            "mean_balanced_accuracy": mean_balanced_accuracy,
            "mean_roc_auc": mean_roc_auc,
        })

        print(
            f"nu={nu:.2f} | "
            f"Balanced accuracy={mean_balanced_accuracy:.4f} | "
            f"ROC-AUC={mean_roc_auc:.4f}"
        )

    # Same selection rule as the nested research experiment:
    # balanced accuracy, then ROC-AUC, then smaller nu.
    selected = max(
        cv_results,
        key=lambda item: (
            item["mean_balanced_accuracy"],
            item["mean_roc_auc"],
            -item["nu"],
        ),
    )

    selected_nu = selected["nu"]

    print(f"\nSelected deployment nu: {selected_nu}")

    # Final refit on every healthy development recording.
    healthy_df = df[df["health_label"] == 0]

    scaler = RobustScaler()

    X_healthy = scaler.fit_transform(
        healthy_df[ANOMALY_FEATURES].to_numpy(dtype=float)
    )

    model = OneClassSVM(
        kernel="rbf",
        nu=selected_nu,
        gamma="scale",
    )

    model.fit(X_healthy)

    bundle = {
        "model": model,
        "scaler": scaler,
        "features": ANOMALY_FEATURES,
        "selected_nu": selected_nu,
        "score_definition": (
            "Negative One-Class SVM decision_function; "
            "positive scores indicate anomaly predictions."
        ),
        "aggregation": "Median anomaly score per bearing",
        "training_healthy_recordings": int(len(healthy_df)),
        "training_healthy_bearings": int(
            healthy_df["bearing_id"].nunique()
        ),
    }

    return bundle, cv_results


# ---------------------------------------------------------
# FAULT DIAGNOSIS: RANDOM FOREST
# ---------------------------------------------------------

def build_fault_model(df):
    print("\n" + "=" * 70)
    print("BUILDING FAULT DIAGNOSIS MODEL")
    print("=" * 70)

    feature_columns = [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in EXCLUDED_FAULT_FEATURES
    ]

    if len(feature_columns) != 29:
        raise ValueError(
            f"Expected 29 fault features, found {len(feature_columns)}."
        )

    X = df[feature_columns].astype(float)
    y = df["class_label"].astype(int)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Fault features contain NaN or infinity.")

    observed_classes = set(y.unique())
    expected_classes = set(CLASS_NAMES.keys())

    if observed_classes != expected_classes:
        raise ValueError(
            f"Expected classes {expected_classes}, "
            f"found {observed_classes}"
        )

    bearing_label_counts = (
        df.groupby("bearing_id")["class_label"].nunique()
    )

    if (bearing_label_counts != 1).any():
        raise ValueError("Inconsistent fault labels within bearings.")

    model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X, y)

    if set(model.classes_) != expected_classes:
        raise ValueError("Final model is missing one or more classes.")

    bundle = {
        "model": model,
        "features": feature_columns,
        "class_names": CLASS_NAMES,
        "aggregation": (
            "Mean recording-level class probabilities per bearing"
        ),
        "training_recordings": int(len(df)),
        "training_bearings": int(df["bearing_id"].nunique()),
    }

    print(f"Training recordings: {len(df)}")
    print(f"Training bearings: {df['bearing_id'].nunique()}")
    print(f"Features: {len(feature_columns)}")
    print(f"Classes: {model.classes_.tolist()}")

    return bundle


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("PADERBORN DEPLOYMENT MODEL BUILDER")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "bearing_id",
        "recording_id",
        "health_label",
        "class_label",
        *ANOMALY_FEATURES,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required dataset columns: {sorted(missing)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Required dataset columns contain missing values.")

    if not np.isfinite(
        df[ANOMALY_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Anomaly features contain non-finite values.")

    if df["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording IDs found.")

    # Confirm one health label and one fault class per bearing.
    for column in ["health_label", "class_label"]:
        counts = df.groupby("bearing_id")[column].nunique()
        if (counts != 1).any():
            raise ValueError(
                f"Inconsistent {column} within bearings."
            )

    print(f"Dataset recordings: {len(df)}")
    print(f"Independent bearings: {df['bearing_id'].nunique()}")

    anomaly_bundle, anomaly_cv = build_anomaly_model(df)

    fault_bundle = build_fault_model(df)

    anomaly_path = OUTPUT_DIR / "anomaly_svm.joblib"
    fault_path = OUTPUT_DIR / "fault_random_forest.joblib"

    joblib.dump(anomaly_bundle, anomaly_path, compress=3)
    joblib.dump(fault_bundle, fault_path, compress=3)

    manifest = {
        "project": "Industrial AI - Asset Health Intelligence",
        "dataset": "Paderborn University Bearing Dataset",
        "artifact_type": "Deployment refit",
        "research_validation_is_separate": True,
        "anomaly_detection": {
            "artifact": anomaly_path.name,
            "model": "OneClassSVM",
            "kernel": "rbf",
            "gamma": "scale",
            "scaler": "RobustScaler",
            "features": ANOMALY_FEATURES,
            "selected_nu": anomaly_bundle["selected_nu"],
            "nu_selection": (
                "Three-fold StratifiedKFold on bearing IDs; "
                "mean balanced accuracy, then mean ROC-AUC, "
                "then smaller nu."
            ),
            "cv_results": anomaly_cv,
        },
        "fault_diagnosis": {
            "artifact": fault_path.name,
            "model": "RandomForestClassifier",
            "n_estimators": 500,
            "max_features": "sqrt",
            "min_samples_leaf": 2,
            "class_weight": "balanced_subsample",
            "features": fault_bundle["features"],
            "classes": CLASS_NAMES,
            "aggregation": (
                "Mean recording-level probabilities per bearing"
            ),
        },
        "training_data": {
            "recordings": int(len(df)),
            "bearings": int(df["bearing_id"].nunique()),
        },
        "limitations": [
            "Deployment refits are not independent validation results.",
            "Models are based on the Paderborn benchmark dataset.",
            "Performance on unseen industrial machines is not established.",
        ],
    }

    manifest_path = OUTPUT_DIR / "manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\n" + "=" * 70)
    print("DEPLOYMENT MODELS CREATED")
    print("=" * 70)

    print(f"Anomaly model: {anomaly_path}")
    print(f"Fault model:   {fault_path}")
    print(f"Manifest:      {manifest_path}")


if __name__ == "__main__":
    main()
