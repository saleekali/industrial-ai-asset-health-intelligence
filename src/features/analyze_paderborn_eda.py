
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "paderborn_all_features.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    print("=" * 65)
    print("PADERBORN BEARING DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    print("\nDataset dimensions:", df.shape)
    print("Unique bearings:", df["bearing_id"].nunique())
    print(
        "Operating conditions:",
        df["operating_condition"].nunique()
    )

    return df


# ============================================================
# FEATURE SELECTION
# ============================================================

def get_feature_columns(df):

    excluded = {
        "health_label",
        "class_label",
        "sample_count",
    }

    return [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in excluded
    ]


# ============================================================
# DATASET DISTRIBUTION
# ============================================================

def analyse_distributions(df):

    print("\n1. HEALTH LABEL DISTRIBUTION")
    print("-" * 50)

    health_counts = df["health_label"].value_counts().sort_index()

    print(health_counts)

    health_counts.rename(
        index={0: "Healthy", 1: "Damaged"}
    ).to_csv(TABLE_DIR / "paderborn_health_distribution.csv")

    print("\n2. FAULT LOCATION DISTRIBUTION")
    print("-" * 50)

    fault_counts = df["fault_location"].value_counts()

    print(fault_counts)

    fault_counts.to_csv(
        TABLE_DIR / "paderborn_fault_distribution.csv"
    )

    print("\n3. RECORDINGS PER BEARING")
    print("-" * 50)

    bearing_counts = df.groupby("bearing_id").size()

    print(bearing_counts.to_string())

    bearing_counts.to_csv(
        TABLE_DIR / "paderborn_bearing_distribution.csv"
    )

    print("\n4. OPERATING CONDITION DISTRIBUTION")
    print("-" * 50)

    condition_counts = df[
        "operating_condition"
    ].value_counts().sort_index()

    print(condition_counts)

    condition_counts.to_csv(
        TABLE_DIR / "paderborn_condition_distribution.csv"
    )

    print("\n5. DAMAGE ORIGIN DISTRIBUTION")
    print("-" * 50)

    print(df["damage_origin"].value_counts())


# ============================================================
# FEATURE STATISTICS
# ============================================================

def calculate_feature_statistics(df, feature_columns):

    print("\n6. FEATURE STATISTICS BY HEALTH LABEL")
    print("-" * 50)

    health_summary = df.groupby("health_label")[
        feature_columns
    ].agg(["mean", "std", "median"])

    health_summary.to_csv(
        TABLE_DIR / "paderborn_features_by_health.csv"
    )

    print(
        health_summary[
            ["rms", "kurtosis", "crest_factor"]
        ].round(4).to_string()
    )

    print("\n7. FEATURE STATISTICS BY FAULT LOCATION")
    print("-" * 50)

    fault_summary = df.groupby("fault_location")[
        feature_columns
    ].agg(["mean", "std", "median"])

    fault_summary.to_csv(
        TABLE_DIR / "paderborn_features_by_fault.csv"
    )

    selected = [
        "rms",
        "kurtosis",
        "crest_factor",
        "dominant_frequency_hz",
        "spectral_entropy",
    ]

    print(
        fault_summary[selected].round(4).to_string()
    )

    print("\n8. FEATURE STATISTICS BY OPERATING CONDITION")
    print("-" * 50)

    condition_summary = df.groupby("operating_condition")[
        feature_columns
    ].agg(["mean", "std", "median"])

    condition_summary.to_csv(
        TABLE_DIR / "paderborn_features_by_condition.csv"
    )

    print(
        condition_summary[
            ["rms", "kurtosis", "crest_factor"]
        ].round(4).to_string()
    )


# ============================================================
# PLOT 1 - HEALTH DISTRIBUTION
# ============================================================

def plot_health_distribution(df):

    counts = (
        df["health_label"]
        .map({0: "Healthy", 1: "Damaged"})
        .value_counts()
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.bar(counts.index, counts.values)

    ax.set_title("Healthy vs Damaged Recordings")
    ax.set_xlabel("Health category")
    ax.set_ylabel("Number of recordings")

    for i, value in enumerate(counts.values):
        ax.text(i, value, str(value), ha="center", va="bottom")

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "eda_health_distribution.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# PLOT 2 - FAULT DISTRIBUTION
# ============================================================

def plot_fault_distribution(df):

    counts = df["fault_location"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(counts.index, counts.values)

    ax.set_title("Recordings by Fault Location")
    ax.set_xlabel("Fault location")
    ax.set_ylabel("Number of recordings")

    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "eda_fault_distribution.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# PLOT 3 - RECORDINGS PER BEARING
# ============================================================

def plot_bearing_distribution(df):

    counts = df.groupby("bearing_id").size()

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(counts.index, counts.values)

    ax.set_title("Recordings per Bearing")
    ax.set_xlabel("Bearing ID")
    ax.set_ylabel("Number of recordings")

    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "eda_bearing_distribution.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# PLOT 4 - OPERATING CONDITIONS
# ============================================================

def plot_condition_distribution(df):

    counts = df["operating_condition"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(counts.index, counts.values)

    ax.set_title("Recordings by Operating Condition")
    ax.set_xlabel("Operating condition")
    ax.set_ylabel("Number of recordings")

    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "eda_operating_conditions.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# PLOT 5 - FEATURE BOXPLOTS
# ============================================================

def plot_feature_boxplots(df):

    features = [
        "rms",
        "standard_deviation",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",
        "spectral_entropy",
        "dominant_frequency_hz",
    ]

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(14, 17),
    )

    for ax, feature in zip(axes.flat, features):

        categories = [
            df.loc[
                df["fault_location"] == fault,
                feature,
            ].dropna().values
            for fault in [
                "healthy",
                "outer_race",
                "inner_race",
                "combined_inner_outer",
            ]
        ]

        ax.boxplot(
            categories,
            tick_labels=[
                "Healthy",
                "Outer",
                "Inner",
                "Combined",
            ],
            showfliers=True,
        )

        ax.set_title(feature)
        ax.set_ylabel(feature)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Vibration Feature Distributions by Fault Location",
        fontsize=15,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "eda_feature_boxplots.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# PLOT 6 - CORRELATION HEATMAP
# ============================================================

def plot_correlation_heatmap(df, feature_columns):

    # Exclude identifiers, targets and acquisition metadata
    # from this feature correlation analysis.
    excluded = {
        "duration_seconds",
        "sampling_rate_hz",
    }

    columns = [
        c for c in feature_columns
        if c not in excluded
    ]

    correlation = df[columns].corr(method="spearman")

    correlation.to_csv(
        TABLE_DIR / "paderborn_feature_correlation.csv"
    )

    fig, ax = plt.subplots(figsize=(18, 15))

    image = ax.imshow(
        correlation,
        aspect="auto",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks(range(len(columns)))
    ax.set_yticks(range(len(columns)))

    ax.set_xticklabels(
        columns,
        rotation=90,
        fontsize=7,
    )

    ax.set_yticklabels(
        columns,
        fontsize=7,
    )

    ax.set_title("Spearman Feature Correlation Matrix")

    fig.colorbar(image, ax=ax, label="Correlation")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "eda_feature_correlation.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# PLOT 7 - FEATURE DISTRIBUTION BY CONDITION
# ============================================================

def plot_features_by_condition(df):

    features = [
        "rms",
        "kurtosis",
        "crest_factor",
        "spectral_entropy",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 10),
    )

    conditions = sorted(df["operating_condition"].unique())

    for ax, feature in zip(axes.flat, features):

        data = [
            df.loc[
                df["operating_condition"] == condition,
                feature,
            ].dropna().values
            for condition in conditions
        ]

        ax.boxplot(
            data,
            tick_labels=conditions,
            showfliers=True,
        )

        ax.set_title(feature)
        ax.set_ylabel(feature)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Feature Variation Across Operating Conditions",
        fontsize=15,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "eda_features_by_condition.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    feature_columns = get_feature_columns(df)

    print("\nNumeric feature columns:", len(feature_columns))

    analyse_distributions(df)

    calculate_feature_statistics(
        df,
        feature_columns,
    )

    plot_health_distribution(df)
    plot_fault_distribution(df)
    plot_bearing_distribution(df)
    plot_condition_distribution(df)

    plot_feature_boxplots(df)

    plot_correlation_heatmap(
        df,
        feature_columns,
    )

    plot_features_by_condition(df)

    print("\n" + "=" * 65)
    print("PADERBORN EDA COMPLETED")
    print("=" * 65)

    print("\nFigures saved in:")
    print(FIGURE_DIR.resolve())

    print("\nTables saved in:")
    print(TABLE_DIR.resolve())


if __name__ == "__main__":
    main()
