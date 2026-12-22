
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "paderborn_all_features.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = (
    PROJECT_ROOT / "experiments"
    / "paderborn_svm_deployment_refit"
)

MODEL_PATH = MODEL_DIR / "paderborn_anomaly_svm.joblib"

FEATURES = [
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
INNER_FOLDS = 3
RANDOM_STATE = 42


def score_validation(train_df, validation_df, nu):
    healthy_train = train_df[
        train_df["health_label"] == 0
    ]

    if healthy_train.empty:
        raise ValueError("No healthy training bearings in fold.")

    scaler = RobustScaler()

    X_train = scaler.fit_transform(
        healthy_train[FEATURES].to_numpy(dtype=float)
    )

    X_validation = scaler.transform(
        validation_df[FEATURES].to_numpy(dtype=float)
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


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    required = ["bearing_id", "health_label", *FEATURES]

    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Missing values found.")

    if not np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite feature values found.")

    bearing_table = (
        df.groupby("bearing_id")
        .agg(health_label=("health_label", "first"))
        .reset_index()
    )

    if len(bearing_table) != 32:
        raise ValueError(
            f"Expected 32 bearings, found {len(bearing_table)}."
        )

    if (
        df.groupby("bearing_id")["health_label"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("Inconsistent bearing labels.")

    bearing_ids = bearing_table["bearing_id"].to_numpy()
    labels = bearing_table["health_label"].to_numpy()

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected health labels 0 and 1.")

    splitter = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_scores = {nu: [] for nu in NU_VALUES}

    print("PADERBORN DEPLOYMENT HYPERPARAMETER SELECTION")
    print("=" * 60)

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(bearing_ids, labels), start=1
    ):
        train_ids = bearing_ids[train_idx]
        val_ids = bearing_ids[val_idx]

        train_df = df[df["bearing_id"].isin(train_ids)]
        validation_df = df[df["bearing_id"].isin(val_ids)]

        print(f"\nFold {fold}/{INNER_FOLDS}")

        for nu in NU_VALUES:
            results = score_validation(
                train_df,
                validation_df,
                nu,
            )

            y_true = results["actual_label"].to_numpy()
            scores = results["anomaly_score"].to_numpy()
            y_pred = (scores > 0).astype(int)

            balanced_acc = balanced_accuracy_score(
                y_true, y_pred
            )

            auc = roc_auc_score(y_true, scores)

            fold_scores[nu].append({
                "balanced_accuracy": float(balanced_acc),
                "roc_auc": float(auc),
            })

            print(
                f"nu={nu:.2f} | "
                f"Balanced accuracy={balanced_acc:.4f} | "
                f"ROC-AUC={auc:.4f}"
            )

    summary = {}

    for nu, values in fold_scores.items():
        summary[nu] = {
            "mean_balanced_accuracy": float(
                np.mean([
                    item["balanced_accuracy"]
                    for item in values
                ])
            ),
            "mean_roc_auc": float(
                np.mean([
                    item["roc_auc"]
                    for item in values
                ])
            ),
        }

    selected_nu = max(
        NU_VALUES,
        key=lambda value: (
            summary[value]["mean_balanced_accuracy"],
            summary[value]["mean_roc_auc"],
            -value,
        ),
    )

    print("\nHYPERPARAMETER SELECTION")
    print("=" * 60)

    for nu, metrics in summary.items():
        print(
            f"nu={nu:.2f} | "
            f"Balanced accuracy="
            f"{metrics['mean_balanced_accuracy']:.4f} | "
            f"ROC-AUC={metrics['mean_roc_auc']:.4f}"
        )

    print(f"\nSelected deployment nu: {selected_nu}")

    # Final deployment fit: all six healthy bearings.
    healthy_df = df[df["health_label"] == 0]

    healthy_bearings = healthy_df["bearing_id"].nunique()

    if healthy_bearings != 6:
        raise ValueError(
            f"Expected 6 healthy bearings, found {healthy_bearings}."
        )

    scaler = RobustScaler()

    X_healthy = scaler.fit_transform(
        healthy_df[FEATURES].to_numpy(dtype=float)
    )

    model = OneClassSVM(
        kernel="rbf",
        nu=selected_nu,
        gamma="scale",
    )

    model.fit(X_healthy)

    artifact = {
        "model": model,
        "scaler": scaler,
        "features": FEATURES,
        "selected_nu": selected_nu,
        "kernel": "rbf",
        "gamma": "scale",
        "training_bearings": sorted(
            healthy_df["bearing_id"].unique().tolist()
        ),
        "training_recordings": int(len(healthy_df)),
        "training_healthy_bearings": int(healthy_bearings),
        "selection_method": (
            "3-fold bearing-level stratified CV; "
            "mean balanced accuracy, then mean ROC-AUC, "
            "then smaller nu"
        ),
        "threshold": 0.0,
        "research_validation": (
            "Separate nested validation results remain unchanged."
        ),
    }

    joblib.dump(artifact, MODEL_PATH)

    with open(
        OUTPUT_DIR / "deployment_selection.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "selected_nu": selected_nu,
                "candidate_results": {
                    str(nu): metrics
                    for nu, metrics in summary.items()
                },
                "training_healthy_bearings": healthy_bearings,
                "training_recordings": int(len(healthy_df)),
                "interpretation": (
                    "Deployment refit selection results, "
                    "not independent validation metrics."
                ),
            },
            file,
            indent=4,
        )

    print("\nDEPLOYMENT MODEL SAVED")
    print("=" * 60)
    print(MODEL_PATH)
    print(f"Healthy bearings used: {healthy_bearings}")
    print(f"Training recordings: {len(healthy_df)}")
    print(f"Selected nu: {selected_nu}")


if __name__ == "__main__":
    main()
