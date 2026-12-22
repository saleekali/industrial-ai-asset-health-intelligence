
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "paderborn_one_class_svm"

FEATURE_COLUMNS = [
    "signal_mean", "rms", "standard_deviation", "peak_amplitude",
    "peak_to_peak", "kurtosis", "skewness", "crest_factor",
    "dominant_frequency_hz", "spectral_centroid_hz",
    "spectral_bandwidth_hz", "spectral_entropy",
    "total_spectral_power",
    "band_power_ratio_0_500hz",
    "band_power_ratio_500_1000hz",
    "band_power_ratio_1000_2000hz",
    "band_power_ratio_2000_5000hz",
    "band_power_ratio_5000_10000hz",
    "band_power_ratio_10000_20000hz",
    "band_power_ratio_20000_32000hz",
    "band_power_ratio_32000_40000hz",
]

RANDOM_STATE = 42
NU = 0.05
GAMMA = "scale"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    required = ["bearing_id", "health_label", *FEATURE_COLUMNS]

    if df[required].isna().any().any():
        raise ValueError("Missing values found in required columns.")

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values found.")

    bearing_labels = df.groupby("bearing_id")["health_label"].nunique()
    if (bearing_labels != 1).any():
        raise ValueError("Inconsistent health labels within a bearing.")

    healthy_bearings = sorted(
        df.loc[df["health_label"] == 0, "bearing_id"].unique()
    )
    damaged_bearings = sorted(
        df.loc[df["health_label"] == 1, "bearing_id"].unique()
    )

    fold_metrics = []
    prediction_results = []

    print("PADERBORN ONE-CLASS SVM")
    print("=" * 60)
    print(f"Recordings: {len(df)}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Healthy bearings: {len(healthy_bearings)}")
    print(f"Damaged bearings: {len(damaged_bearings)}")
    print(f"Kernel: RBF | nu: {NU} | gamma: {GAMMA}")
    print("\nHealthy-bearing leave-one-out evaluation")

    for fold, held_out in enumerate(healthy_bearings, start=1):
        training_bearings = [
            bearing for bearing in healthy_bearings
            if bearing != held_out
        ]

        train_df = df[
            df["bearing_id"].isin(training_bearings)
            & (df["health_label"] == 0)
        ].copy()

        test_df = df[
            (df["bearing_id"] == held_out)
            | (df["health_label"] == 1)
        ].copy()

        X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)

        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = OneClassSVM(
            kernel="rbf",
            nu=NU,
            gamma=GAMMA,
        )

        model.fit(X_train_scaled)

        # Higher scores indicate greater anomaly.
        test_df["anomaly_score"] = -model.decision_function(
            X_test_scaled
        )

        bearing_results = (
            test_df.groupby("bearing_id")
            .agg(
                actual_label=("health_label", "first"),
                anomaly_score=("anomaly_score", "median"),
            )
            .reset_index()
        )

        # The default One-Class SVM decision boundary is zero.
        bearing_results["predicted_label"] = (
            bearing_results["anomaly_score"] > 0
        ).astype(int)

        y_true = bearing_results["actual_label"].to_numpy()
        y_pred = bearing_results["predicted_label"].to_numpy()
        y_score = bearing_results["anomaly_score"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        metrics = {
            "fold": fold,
            "held_out_healthy_bearing": held_out,
            "training_healthy_bearings": len(training_bearings),
            "test_bearings": len(bearing_results),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_score),
        }

        fold_metrics.append(metrics)

        bearing_results["fold"] = fold
        bearing_results["held_out_healthy_bearing"] = held_out
        prediction_results.append(bearing_results)

        print(
            f"Fold {fold}/6 | Held out: {held_out} | "
            f"Recall: {metrics['recall']:.3f} | "
            f"F1: {metrics['f1']:.3f} | "
            f"ROC-AUC: {metrics['roc_auc']:.3f}"
        )

    metrics_df = pd.DataFrame(fold_metrics)
    predictions_df = pd.concat(prediction_results, ignore_index=True)

    metrics_df.to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)
    predictions_df.to_csv(
        OUTPUT_DIR / "bearing_predictions.csv", index=False
    )

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]

    print("\nMEAN RESULTS ACROSS SIX FOLDS")
    print("-" * 60)
    print(metrics_df[metric_columns].mean().round(4).to_string())

    print("\nOUTPUT FILES")
    print(OUTPUT_DIR / "fold_metrics.csv")
    print(OUTPUT_DIR / "bearing_predictions.csv")


if __name__ == "__main__":
    main()
