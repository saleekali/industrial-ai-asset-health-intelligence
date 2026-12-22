
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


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
    / "figures"
    / "paderborn_bearing_feature_separation.png"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "spectral_entropy",
    "kurtosis",
    "crest_factor",
]

CONDITIONS = [
    "N09_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
    "N15_M07_F10",
]


def main():

    df = pd.read_csv(INPUT_PATH)

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(18, 12),
    )

    for row, feature in enumerate(FEATURES):

        for col, condition in enumerate(CONDITIONS):

            ax = axes[row, col]

            subset = df[
                df["operating_condition"] == condition
            ]

            healthy = subset.loc[
                subset["health_label"] == 0,
                feature,
            ].dropna()

            damaged = subset.loc[
                subset["health_label"] == 1,
                feature,
            ].dropna()

            ax.boxplot(
                [healthy, damaged],
                tick_labels=["Healthy", "Damaged"],
                showfliers=True,
            )

            ax.set_title(
                f"{feature}\n{condition}"
            )

            ax.set_ylabel(feature)
            ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Bearing-Level Feature Separation by Operating Condition",
        fontsize=16,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Feature separation figure saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
