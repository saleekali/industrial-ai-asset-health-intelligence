
from pathlib import Path

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_all_features.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "paderborn_health_by_condition.csv"
)


def main():

    df = pd.read_csv(DATA_PATH)

    features = [
        "rms",
        "standard_deviation",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",
        "dominant_frequency_hz",
        "spectral_entropy",
    ]

    summary = (
        df.groupby(
            ["operating_condition", "health_label"]
        )[features]
        .agg(["count", "mean", "median", "std"])
    )

    summary.to_csv(OUTPUT_PATH)

    print("=" * 70)
    print("HEALTH COMPARISON WITHIN OPERATING CONDITIONS")
    print("=" * 70)

    for condition in sorted(df["operating_condition"].unique()):

        print(f"\nOPERATING CONDITION: {condition}")
        print("-" * 70)

        subset = df[df["operating_condition"] == condition]

        comparison = (
            subset.groupby("health_label")[features]
            .agg(["count", "mean", "median", "std"])
        )

        print(
            comparison.round(4).to_string()
        )

    print("\nSaved comparison:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
