
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "paderborn_bearing_level_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "tables"

DIFFICULT_BEARINGS = ["KA05", "KA06", "KA07", "KA08", "KI07"]

FEATURES = [
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "crest_factor",
    "spectral_entropy",
    "dominant_frequency_hz",
]


def main():
    df = pd.read_csv(INPUT_PATH)

    rows = []

    for condition in sorted(df["operating_condition"].unique()):
        condition_df = df[
            df["operating_condition"] == condition
        ]

        healthy = condition_df[
            condition_df["health_label"] == 0
        ]

        difficult = condition_df[
            condition_df["bearing_id"].isin(DIFFICULT_BEARINGS)
        ]

        for feature in FEATURES:
            reference = healthy[feature].dropna()

            median = reference.median()
            mad = np.median(np.abs(reference - median))

            # Robust standard deviation estimate.
            robust_scale = 1.4826 * mad

            for _, row in difficult.iterrows():
                if robust_scale > 0:
                    robust_z = (row[feature] - median) / robust_scale
                else:
                    robust_z = np.nan

                rows.append({
                    "bearing_id": row["bearing_id"],
                    "operating_condition": condition,
                    "feature": feature,
                    "bearing_value": row[feature],
                    "healthy_median": median,
                    "healthy_mad": mad,
                    "robust_z_score": robust_z,
                    "absolute_robust_z": abs(robust_z),
                })

    result = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        OUTPUT_DIR / "paderborn_healthy_feature_deviations.csv"
    )

    result.to_csv(output_path, index=False)

    print("ROBUST DEVIATION FROM HEALTHY BEARINGS")
    print("=" * 70)

    summary = (
        result.groupby("feature")
        .agg(
            mean_absolute_robust_z=("absolute_robust_z", "mean"),
            median_absolute_robust_z=("absolute_robust_z", "median"),
            observations=("absolute_robust_z", "count"),
        )
        .sort_values("mean_absolute_robust_z", ascending=False)
    )

    print("\nFEATURE SEPARATION SUMMARY")
    print(summary.round(3).to_string())

    print("\nDEVIATIONS BY DIFFICULT BEARING")
    pivot = result.pivot_table(
        index="bearing_id",
        columns="feature",
        values="robust_z_score",
    )

    print(pivot.round(2).to_string())

    print("\nSaved:")
    print(output_path)


if __name__ == "__main__":
    main()
