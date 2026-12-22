
from pathlib import Path

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
)

PREDICTION_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "paderborn_svm_nested_validation"
    / "out_of_fold_predictions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "nested_svm_error_feature_comparison.csv"
)

FEATURES = [
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "crest_factor",
    "spectral_entropy",
    "dominant_frequency_hz",
]

ERROR_BEARINGS = ["K002", "KA05", "KA08"]


def main():
    df = pd.read_csv(FEATURE_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    errors = predictions[
        predictions["bearing_id"].isin(ERROR_BEARINGS)
    ].copy()

    rows = []

    for _, error in errors.iterrows():
        bearing_id = error["bearing_id"]

        bearing_data = df[df["bearing_id"] == bearing_id]

        for condition in sorted(df["operating_condition"].unique()):
            condition_data = df[
                (df["operating_condition"] == condition)
                & (df["health_label"] == 0)
            ]

            target = bearing_data[
                bearing_data["operating_condition"] == condition
            ]

            if target.empty or condition_data.empty:
                continue

            for feature in FEATURES:
                healthy_median = condition_data[feature].median()
                healthy_std = condition_data[feature].std()
                target_median = target[feature].median()

                if healthy_std == 0 or pd.isna(healthy_std):
                    z_score = np.nan
                else:
                    z_score = (
                        target_median - healthy_median
                    ) / healthy_std

                rows.append({
                    "bearing_id": bearing_id,
                    "actual_label": int(error["actual_label"]),
                    "predicted_label": int(error["predicted_label"]),
                    "anomaly_score": float(error["anomaly_score"]),
                    "operating_condition": condition,
                    "feature": feature,
                    "bearing_feature_median": target_median,
                    "healthy_reference_median": healthy_median,
                    "healthy_reference_std": healthy_std,
                    "standardized_difference": z_score,
                })

    result = pd.DataFrame(rows)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\nNESTED SVM ERROR FEATURE INVESTIGATION")
    print("=" * 70)

    for bearing_id in ERROR_BEARINGS:
        print(f"\nBEARING: {bearing_id}")

        bearing_result = result[
            result["bearing_id"] == bearing_id
        ]

        print(
            bearing_result[
                [
                    "operating_condition",
                    "feature",
                    "bearing_feature_median",
                    "healthy_reference_median",
                    "standardized_difference",
                ]
            ].round(4).to_string(index=False)
        )

    print("\nSaved report:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
