
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_all_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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

    # One row per bearing and operating condition.
    bearing_summary = (
        df.groupby(
            [
                "bearing_id",
                "health_label",
                "fault_location",
                "operating_condition",
            ]
        )[features]
        .median()
        .reset_index()
    )

    output_file = (
        OUTPUT_DIR
        / "paderborn_bearing_level_features.csv"
    )

    bearing_summary.to_csv(output_file, index=False)

    print("=" * 70)
    print("BEARING-LEVEL FEATURE ANALYSIS")
    print("=" * 70)

    print("\nTotal bearing-condition observations:")
    print(len(bearing_summary))

    print("\nUnique bearings:")
    print(bearing_summary["bearing_id"].nunique())

    print("\nBearings per health class:")
    print(
        bearing_summary[
            ["bearing_id", "health_label"]
        ]
        .drop_duplicates()["health_label"]
        .value_counts()
        .sort_index()
    )

    print("\nBearings per fault location:")
    print(
        bearing_summary[
            ["bearing_id", "fault_location"]
        ]
        .drop_duplicates()["fault_location"]
        .value_counts()
    )

    print("\nHEALTH COMPARISON BY CONDITION")
    print("=" * 70)

    comparison = (
        bearing_summary
        .groupby(
            ["operating_condition", "health_label"]
        )[features]
        .agg(["count", "mean", "median", "std"])
    )

    print(comparison.round(4).to_string())

    print("\nFAULT LOCATION COMPARISON")
    print("=" * 70)

    fault_comparison = (
        bearing_summary
        .groupby("fault_location")[features]
        .agg(["count", "mean", "median", "std"])
    )

    print(fault_comparison.round(4).to_string())

    print("\nSaved bearing-level dataset:")
    print(output_file)


if __name__ == "__main__":
    main()
