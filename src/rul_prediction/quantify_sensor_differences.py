
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.load_nasa import load_fd001


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
)

MATCH_DIR = BASE_DIR / "engine_trajectory_comparison"

TREND_FILE = (
    BASE_DIR
    / "degradation_pattern_analysis"
    / "sensor_trend_comparison.csv"
)

OUTPUT_DIR = BASE_DIR / "quantitative_sensor_analysis"

TARGET_ENGINES = [67, 78, 8, 83, 9]

WINDOW_SIZE = 30

EPSILON = 1e-12


def load_inputs():
    train_df, test_df, rul_df = load_fd001()

    match_file = MATCH_DIR / "matched_training_engines.csv"

    if not match_file.exists():
        raise FileNotFoundError(
            f"Matched engine file not found: {match_file}"
        )

    if not TREND_FILE.exists():
        raise FileNotFoundError(
            f"Sensor trend file not found: {TREND_FILE}"
        )

    matches = pd.read_csv(match_file)
    trends = pd.read_csv(TREND_FILE)

    return train_df, test_df, rul_df, matches, trends


def validate_inputs(
    train_df,
    test_df,
    matches,
    trends,
):
    required = {
        "unit_number",
        "cycle",
    }

    if not required.issubset(train_df.columns):
        raise ValueError("Training data is missing required columns.")

    if not required.issubset(test_df.columns):
        raise ValueError("Test data is missing required columns.")

    if train_df.duplicated(["unit_number", "cycle"]).any():
        raise ValueError("Duplicate training engine-cycle records.")

    if test_df.duplicated(["unit_number", "cycle"]).any():
        raise ValueError("Duplicate test engine-cycle records.")

    if not {
        "test_engine",
        "unit_number",
        "setting_distance",
    }.issubset(matches.columns):
        raise ValueError("Matched-engine CSV has unexpected columns.")

    if not {
        "unit_number",
        "sensor",
        "last_window_slope_z_score",
    }.issubset(trends.columns):
        raise ValueError("Trend CSV has unexpected columns.")

    missing = (
        set(TARGET_ENGINES)
        - set(test_df["unit_number"].unique())
    )

    if missing:
        raise ValueError(
            f"Missing selected test engines: {sorted(missing)}"
        )


def get_selected_sensors(trends):
    selected = {}

    for engine_id in TARGET_ENGINES:

        engine_trends = trends[
            trends["unit_number"] == engine_id
        ].copy()

        if engine_trends.empty:
            raise ValueError(
                f"No sensor trend data for engine {engine_id}."
            )

        engine_trends["absolute_z"] = (
            engine_trends["last_window_slope_z_score"].abs()
        )

        sensors = (
            engine_trends
            .sort_values("absolute_z", ascending=False)
            .head(6)["sensor"]
            .tolist()
        )

        selected[engine_id] = sensors

    return selected


def get_engine_prefix(
    dataframe,
    engine_id,
    required_cycles,
):
    engine = (
        dataframe[
            dataframe["unit_number"] == engine_id
        ]
        .sort_values("cycle")
        .copy()
    )

    if len(engine) < required_cycles:
        return None

    prefix = engine.iloc[:required_cycles].copy()

    expected_cycles = np.arange(
        1,
        required_cycles + 1,
    )

    if not np.array_equal(
        prefix["cycle"].to_numpy(),
        expected_cycles,
    ):
        raise ValueError(
            f"Engine {engine_id} does not have consecutive "
            f"cycles starting at 1."
        )

    return prefix


def calculate_window_statistics(
    engine_df,
    sensor_columns,
):
    window = engine_df.tail(WINDOW_SIZE).copy()

    if len(window) != WINDOW_SIZE:
        raise ValueError(
            "Not enough observations for the analysis window."
        )

    x = window["cycle"].to_numpy(dtype=float)

    results = {}

    for sensor in sensor_columns:

        values = window[sensor].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {sensor}."
            )

        slope = np.polyfit(x, values, deg=1)[0]

        results[sensor] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "slope": float(slope),
        }

    return results


def safe_z_score(value, reference_values):
    reference_values = np.asarray(
        reference_values,
        dtype=float,
    )

    mean = float(reference_values.mean())
    std = float(reference_values.std(ddof=0))

    if std < EPSILON:
        return np.nan

    return float((value - mean) / std)


def percentile_rank(value, reference_values):
    """
    Empirical percentile using the training reference distribution.
    """

    reference_values = np.asarray(
        reference_values,
        dtype=float,
    )

    less = np.sum(reference_values < value)
    equal = np.sum(reference_values == value)

    return float(
        100.0 * (less + 0.5 * equal) / len(reference_values)
    )


def calculate_trajectory_distance(
    test_engine,
    reference_engine,
    sensor_columns,
    training_means,
    training_stds,
):
    test_window = (
        test_engine
        .sort_values("cycle")
        .tail(WINDOW_SIZE)
    )

    reference_window = (
        reference_engine
        .sort_values("cycle")
        .tail(WINDOW_SIZE)
    )

    if len(test_window) != WINDOW_SIZE:
        raise ValueError("Incomplete test trajectory window.")

    if len(reference_window) != WINDOW_SIZE:
        raise ValueError("Incomplete reference trajectory window.")

    test_values = test_window[
        sensor_columns
    ].to_numpy(dtype=float)

    reference_values = reference_window[
        sensor_columns
    ].to_numpy(dtype=float)

    means = training_means[
        sensor_columns
    ].to_numpy(dtype=float)

    stds = training_stds[
        sensor_columns
    ].to_numpy(dtype=float)

    safe_stds = np.where(
        stds < EPSILON,
        1.0,
        stds,
    )

    test_scaled = (test_values - means) / safe_stds
    reference_scaled = (reference_values - means) / safe_stds

    return float(
        np.sqrt(
            np.mean(
                (test_scaled - reference_scaled) ** 2
            )
        )
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)
    print("NASA FD001: QUANTITATIVE SENSOR DIFFERENCE ANALYSIS")
    print("=" * 75)

    (
        train_df,
        test_df,
        rul_df,
        matches,
        trends,
    ) = load_inputs()

    validate_inputs(
        train_df,
        test_df,
        matches,
        trends,
    )

    selected_sensors = get_selected_sensors(trends)

    # Use the sensors selected for the five earlier trajectory plots.
    all_selected_sensors = sorted(
        set(
            sensor
            for sensors in selected_sensors.values()
            for sensor in sensors
        )
    )

    missing_sensors = (
        set(all_selected_sensors)
        - set(train_df.columns)
    )

    if missing_sensors:
        raise ValueError(
            f"Selected sensors not found: {sorted(missing_sensors)}"
        )

    training_means = train_df[all_selected_sensors].mean()
    training_stds = train_df[all_selected_sensors].std(ddof=0)

    metric_rows = []
    trajectory_rows = []
    engine_rows = []

    for test_engine_id in TARGET_ENGINES:

        print("\n" + "-" * 75)
        print(f"TEST ENGINE {test_engine_id}")

        test_engine = (
            test_df[
                test_df["unit_number"] == test_engine_id
            ]
            .sort_values("cycle")
            .copy()
        )

        observed_cycles = len(test_engine)

        if observed_cycles < WINDOW_SIZE:
            raise ValueError(
                f"Engine {test_engine_id} has fewer than "
                f"{WINDOW_SIZE} observations."
            )

        test_stats = calculate_window_statistics(
            test_engine,
            selected_sensors[test_engine_id],
        )

        # Build a training reference population at the same
        # observed-cycle endpoint.
        eligible_training = []

        for training_engine_id in sorted(
            train_df["unit_number"].unique()
        ):

            prefix = get_engine_prefix(
                train_df,
                int(training_engine_id),
                observed_cycles,
            )

            if prefix is not None:
                eligible_training.append(
                    (int(training_engine_id), prefix)
                )

        if len(eligible_training) < 10:
            raise ValueError(
                f"Too few eligible training engines for "
                f"test engine {test_engine_id}."
            )

        reference_statistics = {}

        for sensor in selected_sensors[test_engine_id]:

            reference_statistics[sensor] = {
                "mean": [],
                "std": [],
                "slope": [],
            }

        for training_engine_id, prefix in eligible_training:

            stats = calculate_window_statistics(
                prefix,
                selected_sensors[test_engine_id],
            )

            for sensor in selected_sensors[test_engine_id]:

                for statistic in ["mean", "std", "slope"]:
                    reference_statistics[sensor][statistic].append(
                        stats[sensor][statistic]
                    )

        # Get the three operating-setting-matched training engines.
        engine_matches = (
            matches[
                matches["test_engine"] == test_engine_id
            ]
            .sort_values("setting_distance")
        )

        if len(engine_matches) != 3:
            raise ValueError(
                f"Expected three matched training engines for "
                f"engine {test_engine_id}."
            )

        matched_ids = (
            engine_matches["unit_number"]
            .astype(int)
            .tolist()
        )

        # Compare test trajectory against matched references.
        distances = []

        for matched_id in matched_ids:

            reference = get_engine_prefix(
                train_df,
                matched_id,
                observed_cycles,
            )

            if reference is None:
                raise ValueError(
                    f"Matched training engine {matched_id} "
                    f"does not have enough cycles."
                )

            distance = calculate_trajectory_distance(
                test_engine,
                reference,
                selected_sensors[test_engine_id],
                training_means,
                training_stds,
            )

            distances.append(distance)

            trajectory_rows.append(
                {
                    "test_engine": test_engine_id,
                    "training_engine": matched_id,
                    "observed_cycles": observed_cycles,
                    "trajectory_rmse": distance,
                    "setting_distance": float(
                        engine_matches.loc[
                            engine_matches["unit_number"] == matched_id,
                            "setting_distance",
                        ].iloc[0]
                    ),
                }
            )

        mean_trajectory_distance = float(
            np.mean(distances)
        )

        median_trajectory_distance = float(
            np.median(distances)
        )

        engine_rows.append(
            {
                "test_engine": test_engine_id,
                "observed_cycles": observed_cycles,
                "matched_training_engines": ",".join(
                    map(str, matched_ids)
                ),
                "mean_trajectory_rmse": mean_trajectory_distance,
                "median_trajectory_rmse": median_trajectory_distance,
            }
        )

        print(f"Observed cycles: {observed_cycles}")
        print(f"Selected sensors: {selected_sensors[test_engine_id]}")
        print(f"Matched training engines: {matched_ids}")
        print(
            f"Mean matched trajectory RMSE: "
            f"{mean_trajectory_distance:.4f}"
        )

        # Sensor-level statistical comparison.
        for sensor in selected_sensors[test_engine_id]:

            for statistic in ["mean", "std", "slope"]:

                test_value = test_stats[sensor][statistic]

                reference_values = (
                    reference_statistics[sensor][statistic]
                )

                matched_values = []

                for matched_id in matched_ids:

                    matched_prefix = get_engine_prefix(
                        train_df,
                        matched_id,
                        observed_cycles,
                    )

                    matched_stats = calculate_window_statistics(
                        matched_prefix,
                        [sensor],
                    )

                    matched_values.append(
                        matched_stats[sensor][statistic]
                    )

                population_mean = float(
                    np.mean(reference_values)
                )

                population_std = float(
                    np.std(reference_values, ddof=0)
                )

                matched_median = float(
                    np.median(matched_values)
                )

                z_score = safe_z_score(
                    test_value,
                    reference_values,
                )

                percentile = percentile_rank(
                    test_value,
                    reference_values,
                )

                metric_rows.append(
                    {
                        "test_engine": test_engine_id,
                        "observed_cycles": observed_cycles,
                        "sensor": sensor,
                        "statistic": statistic,
                        "test_value": test_value,
                        "training_population_mean": population_mean,
                        "training_population_std": population_std,
                        "population_z_score": z_score,
                        "population_percentile": percentile,
                        "matched_reference_median": matched_median,
                        "difference_from_matched_median": (
                            test_value - matched_median
                        ),
                        "absolute_difference_from_matched_median": (
                            abs(test_value - matched_median)
                        ),
                        "eligible_training_engines": len(
                            eligible_training
                        ),
                    }
                )

    metrics_df = pd.DataFrame(metric_rows)
    trajectory_df = pd.DataFrame(trajectory_rows)
    engine_df = pd.DataFrame(engine_rows)

    # Rank sensor differences by absolute population z-score.
    metrics_df["absolute_population_z_score"] = (
        metrics_df["population_z_score"].abs()
    )

    metrics_df = metrics_df.sort_values(
        [
            "test_engine",
            "statistic",
            "absolute_population_z_score",
        ],
        ascending=[True, True, False],
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "sensor_profile_metrics.csv",
        index=False,
    )

    trajectory_df.to_csv(
        OUTPUT_DIR / "matched_trajectory_distances.csv",
        index=False,
    )

    engine_df.to_csv(
        OUTPUT_DIR / "engine_trajectory_summary.csv",
        index=False,
    )

    # Create a sensor-level z-score heatmap for mean, std and slope.
    for statistic in ["mean", "std", "slope"]:

        subset = metrics_df[
            metrics_df["statistic"] == statistic
        ]

        pivot = subset.pivot(
            index="sensor",
            columns="test_engine",
            values="population_z_score",
        )

        fig, ax = plt.subplots(
            figsize=(10, max(5, len(pivot) * 0.45))
        )

        image = ax.imshow(
            pivot.to_numpy(dtype=float),
            aspect="auto",
            cmap="coolwarm",
            vmin=-3,
            vmax=3,
        )

        ax.set_xticks(
            range(len(pivot.columns)),
            [str(value) for value in pivot.columns],
        )

        ax.set_yticks(
            range(len(pivot.index)),
            pivot.index.tolist(),
        )

        ax.set_xlabel("Test engine")
        ax.set_ylabel("Sensor")
        ax.set_title(
            f"Sensor {statistic.title()} Differences "
            "Relative to Training Population"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Training-population z-score",
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"{statistic}_z_score_heatmap.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    # Summarise the largest absolute sensor differences.
    top_differences = (
        metrics_df
        .sort_values(
            "absolute_population_z_score",
            ascending=False,
        )
        .groupby(
            ["test_engine", "statistic"],
            as_index=False,
        )
        .head(5)
    )

    top_differences.to_csv(
        OUTPUT_DIR / "top_sensor_differences.csv",
        index=False,
    )

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "test_engines": TARGET_ENGINES,
        "analysis_window_cycles": WINDOW_SIZE,
        "sensor_selection": (
            "Six sensors per test engine, selected from the "
            "previous temporal-trend analysis."
        ),
        "reference_population": (
            "Training engines with sufficient observations "
            "to reach the same observed-cycle endpoint."
        ),
        "statistics": [
            "Final-window sensor mean",
            "Final-window sensor standard deviation",
            "Final-window linear slope",
            "Standardised trajectory RMSE against matched engines",
        ],
        "limitations": [
            "A 30-cycle window is a descriptive summary.",
            "Population z-scores assume the eligible training "
            "engines provide a useful reference distribution.",
            "The training reference population may differ in "
            "initial wear and degradation stage.",
            "Operating-setting matches do not guarantee equivalent "
            "degradation histories.",
            "Sensors were selected using earlier exploratory analysis.",
            "These comparisons are descriptive and do not establish "
            "causality or explain model errors by themselves.",
            "The five test engines were selected because they had "
            "large LSTM errors; this is a post-hoc analysis.",
        ],
        "engine_summary": engine_df.to_dict(orient="records"),
    }

    with open(
        OUTPUT_DIR / "quantitative_analysis_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 75)
    print("QUANTITATIVE ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nENGINE TRAJECTORY SUMMARY")
    print(
        engine_df.round(4).to_string(index=False)
    )

    print("\nTOP SENSOR DIFFERENCES")
    print(
        top_differences[
            [
                "test_engine",
                "sensor",
                "statistic",
                "population_z_score",
                "population_percentile",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nOUTPUT FILES")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {path.name}")


if __name__ == "__main__":
    main()
