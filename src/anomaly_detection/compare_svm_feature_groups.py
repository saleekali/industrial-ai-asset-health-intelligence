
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
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "paderborn_svm_feature_groups"

RANDOM_STATE = 42
NU = 0.05
GAMMA = "scale"

STATISTICAL_FEATURES = [
    "signal_mean",
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "peak_amplitude",
]

FREQUENCY_FEATURES = [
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

FEATURE_GROUPS = {
    "all_features": STATISTICAL_FEATURES + FREQUENCY_FEATURES,
    "statistical_features": STATISTICAL_FEATURES,
    "frequency_features": FREQUENCY_FEATURES,
}


def evaluate_group(df, feature_columns, group_name, healthy_bearings):
    fold_results = []
    prediction_results = []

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
            train_df[feature_columns].to_numpy(dtype=float)
        )

        X_test = scaler.transform(
            test_df[feature_columns].to_numpy(dtype=float)
        )

        model = OneClassSVM(
            kernel="rbf",
            nu=NU,
            gamma=GAMMA,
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
            "feature_group": group_name,
            "fold": fold,
            "held_out_healthy_bearing": held_out,
            "feature_count": len(feature_columns),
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

        bearing_results["feature_group"] = group_name
        bearing_results["fold"] = fold
        bearing_results["held_out_healthy_bearing"] = held_out
        prediction_results.append(bearing_results)

        print(
            f"{group_name} | Fold {fold}/6 | "
            f"Recall: {metrics['recall']:.3f} | "
            f"Balanced accuracy: {metrics['balanced_accuracy']:.3f} | "
            f"ROC-AUC: {metrics['roc_auc']:.3f}"
        )

    return fold_results, prediction_results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    all_features = sorted({
        feature
        for features in FEATURE_GROUPS.values()
        for feature in features
    })

    required = ["bearing_id", "health_label", *all_features]

    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Missing values found.")

    if not np.isfinite(df[all_features].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values found.")

    healthy_bearings = sorted(
        df.loc[df["health_label"] == 0, "bearing_id"].unique()
    )

    all_metrics = []
    all_predictions = []

    print("ONE-CLASS SVM FEATURE-GROUP COMPARISON")
    print("=" * 70)
    print("Outer evaluation: leave-one-healthy-bearing-out")
    print(f"Healthy bearings: {len(healthy_bearings)}")
    print("Model: RBF One-Class SVM")
    print(f"nu={NU}, gamma={GAMMA}, threshold=0")
    print()

    for group_name, feature_columns in FEATURE_GROUPS.items():
        print(f"\nFEATURE GROUP: {group_name}")
        print(f"Number of features: {len(feature_columns)}")

        fold_results, prediction_results = evaluate_group(
            df,
            feature_columns,
            group_name,
            healthy_bearings,
        )

        all_metrics.extend(fold_results)
        all_predictions.extend(prediction_results)

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    metrics_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "bearing_predictions.csv",
        index=False,
    )

    summary = (
        metrics_df.groupby("feature_group")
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

    summary.to_csv(
        OUTPUT_DIR / "feature_group_summary.csv",
        index=False,
    )

    print("\nFINAL FEATURE-GROUP COMPARISON")
    print("=" * 70)
    print(summary.round(4).to_string(index=False))

    print("\nOUTPUT DIRECTORY")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
