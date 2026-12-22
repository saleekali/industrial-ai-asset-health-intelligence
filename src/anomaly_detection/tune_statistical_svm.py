
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "paderborn_svm_nu_tuning"

NU_VALUES = [0.01, 0.03, 0.05, 0.10, 0.15]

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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    if df[["bearing_id", "health_label", *FEATURES]].isna().any().any():
        raise ValueError("Missing values found.")

    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found.")

    healthy_bearings = sorted(
        df.loc[df["health_label"] == 0, "bearing_id"].unique()
    )

    fold_results = []
    prediction_results = []

    print("ONE-CLASS SVM NU HYPERPARAMETER ANALYSIS")
    print("=" * 70)
    print(f"Healthy bearings: {len(healthy_bearings)}")
    print(f"Features: {len(FEATURES)}")
    print(f"Nu values: {NU_VALUES}")

    for nu in NU_VALUES:
        print(f"\nNU = {nu}")

        for fold, held_out in enumerate(healthy_bearings, start=1):
            training_bearings = [
                bearing for bearing in healthy_bearings
                if bearing != held_out
            ]

            train_df = df[
                df["bearing_id"].isin(training_bearings)
                & (df["health_label"] == 0)
            ]

            test_df = df[
                (df["bearing_id"] == held_out)
                | (df["health_label"] == 1)
            ].copy()

            scaler = RobustScaler()

            X_train = scaler.fit_transform(
                train_df[FEATURES].to_numpy(dtype=float)
            )

            X_test = scaler.transform(
                test_df[FEATURES].to_numpy(dtype=float)
            )

            model = OneClassSVM(
                kernel="rbf",
                nu=nu,
                gamma="scale",
            )

            model.fit(X_train)

            test_df["anomaly_score"] = -model.decision_function(X_test)

            bearing_results = (
                test_df.groupby("bearing_id")
                .agg(
                    actual_label=("health_label", "first"),
                    anomaly_score=("anomaly_score", "median"),
                )
                .reset_index()
            )

            bearing_results["predicted_label"] = (
                bearing_results["anomaly_score"] > 0
            ).astype(int)

            y_true = bearing_results["actual_label"].to_numpy()
            y_pred = bearing_results["predicted_label"].to_numpy()
            y_score = bearing_results["anomaly_score"].to_numpy()

            metrics = {
                "nu": nu,
                "fold": fold,
                "held_out_healthy_bearing": held_out,
                "accuracy": accuracy_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_true, y_score),
                "false_positives": int(
                    ((y_true == 0) & (y_pred == 1)).sum()
                ),
                "false_negatives": int(
                    ((y_true == 1) & (y_pred == 0)).sum()
                ),
            }

            fold_results.append(metrics)

            bearing_results["nu"] = nu
            bearing_results["fold"] = fold
            bearing_results["held_out_healthy_bearing"] = held_out
            prediction_results.append(bearing_results)

            print(
                f"Fold {fold}/6 | "
                f"Recall {metrics['recall']:.3f} | "
                f"Balanced accuracy {metrics['balanced_accuracy']:.3f} | "
                f"ROC-AUC {metrics['roc_auc']:.3f}"
            )

    metrics_df = pd.DataFrame(fold_results)
    predictions_df = pd.concat(prediction_results, ignore_index=True)

    metrics_df.to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)
    predictions_df.to_csv(
        OUTPUT_DIR / "bearing_predictions.csv", index=False
    )

    summary = (
        metrics_df.groupby("nu")
        .agg(
            accuracy=("accuracy", "mean"),
            balanced_accuracy=("balanced_accuracy", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            roc_auc=("roc_auc", "mean"),
            false_positives=("false_positives", "mean"),
            false_negatives=("false_negatives", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(OUTPUT_DIR / "nu_summary.csv", index=False)

    print("\nNU COMPARISON SUMMARY")
    print("=" * 70)
    print(summary.round(4).to_string(index=False))

    print("\nSaved results to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
