
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_DIR = (
    PROJECT_ROOT / "experiments" / "paderborn_isolation_forest_calibrated"
)

OUTPUT_PATH = EXPERIMENT_DIR / "threshold_sensitivity.csv"

QUANTILES = [0, 25, 50, 75, 90, 95, 100]


def main():
    predictions = pd.read_csv(
        EXPERIMENT_DIR / "bearing_predictions.csv"
    )

    calibration = pd.read_csv(
        EXPERIMENT_DIR / "inner_calibration_scores.csv"
    )

    rows = []

    for fold in sorted(predictions["fold"].unique()):
        test = predictions[predictions["fold"] == fold].copy()

        calibration_scores = calibration.loc[
            calibration["outer_fold"] == fold,
            "calibration_anomaly_score",
        ].to_numpy()

        y_true = test["actual_label"].to_numpy()
        scores = test["anomaly_score"].to_numpy()

        for quantile in QUANTILES:
            threshold = float(
                np.percentile(calibration_scores, quantile, method="higher")
            )

            y_pred = (scores > threshold).astype(int)

            healthy_mask = y_true == 0
            damaged_mask = y_true == 1

            false_positives = int(
                ((y_true == 0) & (y_pred == 1)).sum()
            )
            false_negatives = int(
                ((y_true == 1) & (y_pred == 0)).sum()
            )

            rows.append({
                "fold": fold,
                "held_out_healthy_bearing": test[
                    "held_out_healthy_bearing"
                ].iloc[0],
                "calibration_quantile": quantile,
                "threshold": threshold,
                "healthy_bearings_flagged": false_positives,
                "damaged_bearings_missed": false_negatives,
                "healthy_specificity": float(
                    ((y_pred == 0) & healthy_mask).sum()
                    / healthy_mask.sum()
                ),
                "damaged_recall": recall_score(
                    y_true, y_pred, zero_division=0
                ),
                "precision": precision_score(
                    y_true, y_pred, zero_division=0
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    y_true, y_pred
                ),
                "f1": f1_score(y_true, y_pred, zero_division=0),
            })

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)

    summary = (
        results.groupby("calibration_quantile")
        .agg(
            mean_threshold=("threshold", "mean"),
            healthy_false_alarms=("healthy_bearings_flagged", "sum"),
            mean_damaged_recall=("damaged_recall", "mean"),
            mean_specificity=("healthy_specificity", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            mean_precision=("precision", "mean"),
            mean_f1=("f1", "mean"),
        )
        .reset_index()
    )

    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 75)
    print(summary.round(4).to_string(index=False))
    print("\nDetailed fold results saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
