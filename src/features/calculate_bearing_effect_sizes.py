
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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "paderborn_bearing_effect_sizes.csv"
)

FEATURES = [
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "dominant_frequency_hz",
    "spectral_entropy",
]


def cohens_d(healthy, damaged):

    n1 = len(healthy)
    n2 = len(damaged)

    pooled_variance = (
        (n1 - 1) * np.var(healthy, ddof=1)
        + (n2 - 1) * np.var(damaged, ddof=1)
    ) / (n1 + n2 - 2)

    if pooled_variance <= 0:
        return np.nan

    return (
        np.mean(damaged) - np.mean(healthy)
    ) / np.sqrt(pooled_variance)


def cliffs_delta(healthy, damaged):

    # Positive means damaged values tend to be higher.
    # Negative means healthy values tend to be higher.

    differences = (
        damaged[:, None] - healthy[None, :]
    )

    greater = np.sum(differences > 0)
    smaller = np.sum(differences < 0)

    return (
        greater - smaller
    ) / differences.size


def main():

    df = pd.read_csv(INPUT_PATH)

    results = []

    for condition in sorted(
        df["operating_condition"].unique()
    ):

        subset = df[
            df["operating_condition"] == condition
        ]

        healthy_df = subset[
            subset["health_label"] == 0
        ]

        damaged_df = subset[
            subset["health_label"] == 1
        ]

        for feature in FEATURES:

            healthy = healthy_df[
                feature
            ].dropna().to_numpy(dtype=float)

            damaged = damaged_df[
                feature
            ].dropna().to_numpy(dtype=float)

            if len(healthy) < 2 or len(damaged) < 2:
                continue

            results.append({

                "operating_condition": condition,

                "feature": feature,

                "healthy_bearings": len(healthy),

                "damaged_bearings": len(damaged),

                "healthy_mean": np.mean(healthy),

                "damaged_mean": np.mean(damaged),

                "mean_difference_damaged_minus_healthy": (
                    np.mean(damaged) - np.mean(healthy)
                ),

                "median_difference_damaged_minus_healthy": (
                    np.median(damaged) - np.median(healthy)
                ),

                "cohens_d": cohens_d(
                    healthy,
                    damaged
                ),

                "cliffs_delta": cliffs_delta(
                    healthy,
                    damaged
                ),

            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("=" * 75)
    print("BEARING-LEVEL FEATURE EFFECT SIZE ANALYSIS")
    print("=" * 75)

    print("\nObservations per condition:")
    print(
        df.groupby(
            ["operating_condition", "health_label"]
        )["bearing_id"].nunique().to_string()
    )

    print("\nEFFECT SIZE RESULTS")
    print("=" * 75)

    for condition in sorted(
        results_df["operating_condition"].unique()
    ):

        print(f"\n{condition}")
        print("-" * 75)

        subset = results_df[
            results_df["operating_condition"] == condition
        ]

        print(
            subset[
                [
                    "feature",
                    "mean_difference_damaged_minus_healthy",
                    "cohens_d",
                    "cliffs_delta",
                ]
            ].round(4).to_string(index=False)
        )

    print("\nSaved results:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
