
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "paderborn_isolation_forest_calibrated"

RANDOM_STATE = 42
N_ESTIMATORS = 300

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


def fit_detector(training_df):
    """Fit scaler and Isolation Forest using healthy training bearings only."""
    scaler = RobustScaler()
    X_train = scaler.fit_transform(
        training_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    )

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train)

    return scaler, model


def score_bearings(data, scaler, model):
    """Return one median anomaly score per bearing."""
    X = scaler.transform(data[FEATURE_COLUMNS].to_numpy(dtype=float))
    scores = -model.decision_function(X)

    scored = data[["bearing_id", "health_label"]].copy()
    scored["anomaly_score"] = scores

    return (
        scored.groupby("bearing_id")
        .agg(
            actual_label=("health_label", "first"),
            anomaly_score=("anomaly_score", "median"),
        )
        .reset_index()
    )


def calculate_metrics(results, threshold, prefix):
    y_true = results["actual_label"].to_numpy()
    scores = results["anomaly_score"].to_numpy()
    y_pred = (scores > threshold).astype(int)

    return {
        f"{prefix}_threshold": float(threshold),
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        f"{prefix}_precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}_recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}_f1": f1_score(y_true, y_pred, zero_division=0),
        f"{prefix}_roc_auc": roc_auc_score(y_true, scores),
        f"{prefix}_false_positives": int(
            ((y_true == 0) & (y_pred == 1)).sum()
        ),
        f"{prefix}_false_negatives": int(
            ((y_true == 1) & (y_pred == 0)).sum()
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    required = ["bearing_id", "health_label", *FEATURE_COLUMNS]
    if df[required].isna().any().any():
        raise ValueError("Missing values found in required columns.")

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values found.")

    healthy_bearings = sorted(
        df.loc[df["health_label"] == 0, "bearing_id"].unique()
    )

    damaged_bearings = sorted(
        df.loc[df["health_label"] == 1, "bearing_id"].unique()
    )

    fold_rows = []
    prediction_rows = []
    calibration_rows = []

    print("CALIBRATED ISOLATION FOREST")
    print("=" * 65)
    print("Outer evaluation: leave-one-healthy-bearing-out")
    print("Inner calibration: leave-one-healthy-bearing-out")
    print("Calibration quantile: 95th percentile (higher method)")
    print()

    for fold, held_out in enumerate(healthy_bearings, start=1):
        available_healthy = [
            bearing for bearing in healthy_bearings
            if bearing != held_out
        ]

        # Inner out-of-fold calibration scores.
        inner_scores = []

        for calibration_bearing in available_healthy:
            inner_training_bearings = [
                bearing for bearing in available_healthy
                if bearing != calibration_bearing
            ]

            inner_train = df[
                df["bearing_id"].isin(inner_training_bearings)
                & (df["health_label"] == 0)
            ]

            inner_calibration = df[
                df["bearing_id"] == calibration_bearing
            ]

            inner_scaler, inner_model = fit_detector(inner_train)
            scored = score_bearings(
                inner_calibration, inner_scaler, inner_model
            )

            inner_scores.append(float(scored["anomaly_score"].iloc[0]))

            calibration_rows.append({
                "outer_fold": fold,
                "outer_held_out_bearing": held_out,
                "calibration_bearing": calibration_bearing,
                "calibration_anomaly_score": inner_scores[-1],
            })

        # With five calibration bearings, the 95th percentile using
        # method="higher" will generally be the maximum observed score.
        threshold = float(
            np.quantile(np.array(inner_scores), 0.95, method="higher")
        )

        # Refit on all five healthy bearings available to this outer fold.
        outer_train = df[
            df["bearing_id"].isin(available_healthy)
            & (df["health_label"] == 0)
        ]

        outer_test = df[
            (df["bearing_id"] == held_out)
            | (df["health_label"] == 1)
        ]

        scaler, model = fit_detector(outer_train)
        results = score_bearings(outer_test, scaler, model)

        # Compare default zero threshold with calibrated threshold.
        default_metrics = calculate_metrics(results, 0.0, "default")
        calibrated_metrics = calculate_metrics(
            results, threshold, "calibrated"
        )

        fold_result = {
            "fold": fold,
            "held_out_healthy_bearing": held_out,
            "calibration_bearing_count": len(inner_scores),
            "calibration_threshold": threshold,
            **default_metrics,
            **calibrated_metrics,
        }
        fold_rows.append(fold_result)

        results["fold"] = fold
        results["held_out_healthy_bearing"] = held_out
        results["calibration_threshold"] = threshold
        results["default_prediction"] = (
            results["anomaly_score"] > 0.0
        ).astype(int)
        results["calibrated_prediction"] = (
            results["anomaly_score"] > threshold
        ).astype(int)

        prediction_rows.append(results)

        print(
            f"Fold {fold}/6 | Held out {held_out} | "
            f"Threshold {threshold:.5f} | "
            f"Default FP {default_metrics['default_false_positives']} | "
            f"Calibrated FP {calibrated_metrics['calibrated_false_positives']} | "
            f"Calibrated recall {calibrated_metrics['calibrated_recall']:.3f}"
        )

    metrics_df = pd.DataFrame(fold_rows)
    predictions_df = pd.concat(prediction_rows, ignore_index=True)
    calibration_df = pd.DataFrame(calibration_rows)

    metrics_df.to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)
    predictions_df.to_csv(OUTPUT_DIR / "bearing_predictions.csv", index=False)
    calibration_df.to_csv(
        OUTPUT_DIR / "inner_calibration_scores.csv", index=False
    )

    summary_columns = [
        "default_accuracy",
        "default_balanced_accuracy",
        "default_precision",
        "default_recall",
        "default_f1",
        "default_roc_auc",
        "default_false_positives",
        "calibrated_accuracy",
        "calibrated_balanced_accuracy",
        "calibrated_precision",
        "calibrated_recall",
        "calibrated_f1",
        "calibrated_roc_auc",
        "calibrated_false_positives",
        "calibrated_false_negatives",
    ]

    print("\nMEAN RESULTS ACROSS OUTER FOLDS")
    print("-" * 65)
    print(metrics_df[summary_columns].mean().round(4).to_string())

    print("\nOUTPUT DIRECTORY")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
