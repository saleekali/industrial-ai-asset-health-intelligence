
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "paderborn_isolation_forest"

RANDOM_STATE = 42
N_ESTIMATORS = 300

FEATURE_COLUMNS = [
    "signal_mean",
    "rms",
    "standard_deviation",
    "peak_amplitude",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_entropy",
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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "bearing_id",
        "health_label",
        *FEATURE_COLUMNS,
    ]

    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values found in required columns.")

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Infinite or non-finite feature values found.")

    bearing_labels = df.groupby("bearing_id")["health_label"].nunique()
    if (bearing_labels != 1).any():
        raise ValueError("A bearing has inconsistent health labels.")

    healthy_bearings = sorted(
        df.loc[df["health_label"] == 0, "bearing_id"].unique()
    )
    damaged_bearings = sorted(
        df.loc[df["health_label"] == 1, "bearing_id"].unique()
    )

    if len(healthy_bearings) < 2:
        raise ValueError("At least two healthy bearings are required.")

    print("PADERBORN ISOLATION FOREST")
    print("=" * 60)
    print(f"Recordings: {len(df)}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Healthy bearings: {len(healthy_bearings)}")
    print(f"Damaged bearings: {len(damaged_bearings)}")
    print("\nHealthy-bearing leave-one-out evaluation")

    fold_metrics = []
    fold_predictions = []

    for fold_number, held_out_bearing in enumerate(healthy_bearings, start=1):
        training_bearings = [
            bearing
            for bearing in healthy_bearings
            if bearing != held_out_bearing
        ]

        train_df = df[
            df["bearing_id"].isin(training_bearings)
            & (df["health_label"] == 0)
        ].copy()

        test_df = df[
            (df["bearing_id"] == held_out_bearing)
            | (df["health_label"] == 1)
        ].copy()

        X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)

        # Fit preprocessing only on the healthy training bearings.
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = IsolationForest(
            n_estimators=N_ESTIMATORS,
            contamination="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(X_train_scaled)

        # Positive anomaly scores indicate observations below
        # the Isolation Forest's learned decision threshold.
        test_df["anomaly_score"] = -model.decision_function(X_test_scaled)

        # Aggregate the four operating-condition recordings
        # into one median score per independent bearing.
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

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        metrics = {
            "fold": fold_number,
            "held_out_healthy_bearing": held_out_bearing,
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

        bearing_results["fold"] = fold_number
        bearing_results["held_out_healthy_bearing"] = held_out_bearing
        fold_predictions.append(bearing_results)

        print(
            f"Fold {fold_number}/6 | "
            f"Held out: {held_out_bearing} | "
            f"Recall: {metrics['recall']:.3f} | "
            f"F1: {metrics['f1']:.3f} | "
            f"ROC-AUC: {metrics['roc_auc']:.3f}"
        )

    metrics_df = pd.DataFrame(fold_metrics)
    predictions_df = pd.concat(fold_predictions, ignore_index=True)

    metrics_path = OUTPUT_DIR / "fold_metrics.csv"
    predictions_path = OUTPUT_DIR / "bearing_predictions.csv"
    summary_path = OUTPUT_DIR / "summary.json"

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]

    summary = {
        "experiment": "Paderborn Isolation Forest",
        "evaluation": "Leave-one-healthy-bearing-out",
        "independent_healthy_bearings": len(healthy_bearings),
        "damaged_bearings_evaluated_per_fold": len(damaged_bearings),
        "number_of_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
        "threshold": "Isolation Forest decision_function threshold of zero",
        "mean_fold_metrics": {
            column: float(metrics_df[column].mean())
            for column in metric_columns
        },
        "std_fold_metrics": {
            column: float(metrics_df[column].std(ddof=1))
            for column in metric_columns
        },
        "limitations": [
            "Only six independent healthy bearings are available.",
            "The same damaged bearings are evaluated in every fold.",
            "Recordings are aggregated to one median anomaly score per bearing.",
            "The results are specific to this dataset and evaluation design.",
        ],
    }

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nMEAN RESULTS ACROSS SIX FOLDS")
    print("-" * 60)
    print(metrics_df[metric_columns].mean().round(4).to_string())

    print("\nOUTPUT FILES")
    print(metrics_path)
    print(predictions_path)
    print(summary_path)


if __name__ == "__main__":
    main()
