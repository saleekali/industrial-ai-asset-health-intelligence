
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "tables"

DIFFICULT_BEARINGS = ["KA05", "KA06", "KA07", "KA08", "KI07"]

FEATURES = [
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "crest_factor",
    "spectral_entropy",
    "spectral_centroid_hz",
    "dominant_frequency_hz",
]

def main():
    df = pd.read_csv(INPUT_PATH)

    selected = df[
        df["bearing_id"].isin(DIFFICULT_BEARINGS)
        | (df["health_label"] == 0)
    ].copy()

    # Aggregate recordings within each bearing and condition.
    bearing_features = (
        selected.groupby(
            ["bearing_id", "health_label", "operating_condition"]
        )[FEATURES]
        .median()
        .reset_index()
    )

    output_rows = []

    for condition in sorted(bearing_features["operating_condition"].unique()):
        subset = bearing_features[
            bearing_features["operating_condition"] == condition
        ]

        healthy = subset[subset["health_label"] == 0]
        difficult = subset[
            subset["bearing_id"].isin(DIFFICULT_BEARINGS)
        ]

        for feature in FEATURES:
            healthy_median = healthy[feature].median()

            for _, row in difficult.iterrows():
                output_rows.append({
                    "operating_condition": condition,
                    "bearing_id": row["bearing_id"],
                    "feature": feature,
                    "bearing_value": row[feature],
                    "healthy_group_median": healthy_median,
                    "difference_from_healthy_median": (
                        row[feature] - healthy_median
                    ),
                })

    result = pd.DataFrame(output_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "paderborn_svm_missed_bearing_features.csv"
    result.to_csv(output_path, index=False)

    print("DIFFICULT BEARING FEATURE COMPARISON")
    print("=" * 65)

    for feature in FEATURES:
        print(f"\nFEATURE: {feature}")

        feature_data = result[result["feature"] == feature]

        print(
            feature_data.pivot(
                index="bearing_id",
                columns="operating_condition",
                values="difference_from_healthy_median",
            ).round(4).to_string()
        )

    print("\nSaved:")
    print(output_path)


if __name__ == "__main__":
    main()
