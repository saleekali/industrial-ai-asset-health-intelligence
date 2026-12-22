
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.load_nasa import load_fd001


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
    / "degradation_pattern_analysis"
)

ERROR_FILE = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
    / "error_analysis"
    / "engine_level_error_analysis.csv"
)

TARGET_ENGINES = [67, 78, 8, 83, 9]

WINDOW_SIZE = 30
TRAINING_WINDOW_STRIDE = 5
TOP_SENSORS = 6


def get_sensor_columns(train_df: pd.DataFrame) -> list[str]:
    """Select variable sensor columns from training data."""

    sensors = [
        f"sensor_{i}"
        for i in range(1, 22)
        if f"sensor_{i}" in train_df.columns
    ]

    sensors = [
        sensor
        for sensor in sensors
        if train_df[sensor].std(ddof=0) > 0
    ]

    if not sensors:
        raise ValueError("No variable sensor columns found.")

    return sensors


def validate_inputs(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:

    required = {"unit_number", "cycle"}

    if not required.issubset(train_df.columns):
        raise ValueError("Training data is missing engine or cycle columns.")

    if not required.issubset(test_df.columns):
        raise ValueError("Test data is missing engine or cycle columns.")

    if train_df.empty or test_df.empty:
        raise ValueError("Training or test data is empty.")

    if train_df.duplicated(["unit_number", "cycle"]).any():
        raise ValueError("Duplicate training engine-cycle records found.")

    if test_df.duplicated(["unit_number", "cycle"]).any():
        raise ValueError("Duplicate test engine-cycle records found.")

    available_engines = set(test_df["unit_number"].unique())

    missing = set(TARGET_ENGINES) - available_engines

    if missing:
        raise ValueError(f"Missing selected test engines: {missing}")


def calculate_window_slope(
    values: np.ndarray,
) -> float:
    """Calculate the linear trend per cycle inside a window."""

    values = np.asarray(values, dtype=float)

    if len(values) != WINDOW_SIZE:
        raise ValueError(
            f"Expected {WINDOW_SIZE} observations, got {len(values)}."
        )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite sensor values detected.")

    x = np.arange(len(values), dtype=float)

    slope = np.polyfit(x, values, deg=1)[0]

    return float(slope)


def extract_training_window_slopes(
    train_df: pd.DataFrame,
    sensor_columns: list[str],
) -> dict[str, list[float]]:
    """
    Build reference distributions of 30-cycle sensor slopes
    using training engines only.
    """

    reference = {
        sensor: []
        for sensor in sensor_columns
    }

    for _, engine in train_df.groupby("unit_number", sort=True):

        engine = engine.sort_values("cycle")

        values = engine[sensor_columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Invalid training sensor values detected.")

        n_rows = len(engine)

        if n_rows < WINDOW_SIZE:
            continue

        starts = list(
            range(
                0,
                n_rows - WINDOW_SIZE + 1,
                TRAINING_WINDOW_STRIDE,
            )
        )

        final_start = n_rows - WINDOW_SIZE

        if final_start not in starts:
            starts.append(final_start)

        for start in starts:
            window = values[
                start:start + WINDOW_SIZE
            ]

            for index, sensor in enumerate(sensor_columns):
                slope = calculate_window_slope(
                    window[:, index]
                )

                reference[sensor].append(slope)

    for sensor, slopes in reference.items():
        if len(slopes) < 10:
            raise ValueError(
                f"Insufficient training windows for {sensor}."
            )

    return reference


def calculate_engine_window_metrics(
    engine_df: pd.DataFrame,
    sensor_columns: list[str],
) -> list[dict]:

    engine_df = engine_df.sort_values("cycle")

    values = engine_df[sensor_columns].to_numpy(dtype=float)

    if len(values) < WINDOW_SIZE:
        raise ValueError(
            f"Engine has fewer than {WINDOW_SIZE} observations."
        )

    if not np.isfinite(values).all():
        raise ValueError("Invalid test sensor values detected.")

    first_window = values[:WINDOW_SIZE]
    last_window = values[-WINDOW_SIZE:]

    first_cycle = int(engine_df["cycle"].iloc[0])
    final_cycle = int(engine_df["cycle"].iloc[-1])

    results = []

    for index, sensor in enumerate(sensor_columns):

        first_values = first_window[:, index]
        last_values = last_window[:, index]
        complete_values = values[:, index]

        first_slope = calculate_window_slope(first_values)
        last_slope = calculate_window_slope(last_values)

        full_slope = float(
            np.polyfit(
                engine_df["cycle"].to_numpy(dtype=float),
                complete_values,
                deg=1,
            )[0]
        )

        results.append(
            {
                "sensor": sensor,
                "first_window_slope": first_slope,
                "last_window_slope": last_slope,
                "full_trajectory_slope": full_slope,
                "first_window_mean": float(first_values.mean()),
                "last_window_mean": float(last_values.mean()),
                "first_to_last_mean_change": float(
                    last_values.mean() - first_values.mean()
                ),
                "observed_cycles": len(engine_df),
                "first_cycle": first_cycle,
                "final_cycle": final_cycle,
            }
        )

    return results


def compare_test_engines_with_training(
    test_df: pd.DataFrame,
    train_reference: dict[str, list[float]],
    sensor_columns: list[str],
    error_df: pd.DataFrame,
) -> pd.DataFrame:

    comparison_rows = []

    for engine_id in TARGET_ENGINES:

        engine_df = test_df[
            test_df["unit_number"] == engine_id
        ].sort_values("cycle")

        error_row = error_df[
            error_df["unit_number"] == engine_id
        ]

        if len(error_row) != 1:
            raise ValueError(
                f"Expected one error record for engine {engine_id}."
            )

        error_row = error_row.iloc[0]

        engine_metrics = calculate_engine_window_metrics(
            engine_df,
            sensor_columns,
        )

        for metric in engine_metrics:

            sensor = metric["sensor"]

            reference_slopes = np.asarray(
                train_reference[sensor],
                dtype=float,
            )

            reference_mean = float(reference_slopes.mean())
            reference_std = float(reference_slopes.std(ddof=0))

            if reference_std <= 1e-12:
                slope_z_score = 0.0
            else:
                slope_z_score = (
                    metric["last_window_slope"] - reference_mean
                ) / reference_std

            percentile = float(
                100.0
                * np.mean(
                    reference_slopes
                    <= metric["last_window_slope"]
                )
            )

            comparison_rows.append(
                {
                    "unit_number": engine_id,
                    **metric,
                    "training_window_slope_mean": reference_mean,
                    "training_window_slope_std": reference_std,
                    "last_window_slope_z_score": slope_z_score,
                    "training_slope_percentile": percentile,
                    "actual_rul": float(error_row["actual_rul"]),
                    "lstm_predicted_rul": float(
                        error_row["lstm_predicted"]
                    ),
                    "lstm_absolute_error": float(
                        error_row["lstm_absolute_error"]
                    ),
                }
            )

    return pd.DataFrame(comparison_rows)


def build_engine_summary(
    comparison_df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for engine_id in TARGET_ENGINES:

        engine = comparison_df[
            comparison_df["unit_number"] == engine_id
        ]

        most_unusual = engine.loc[
            engine["last_window_slope_z_score"].abs().idxmax()
        ]

        rows.append(
            {
                "unit_number": engine_id,
                "actual_rul": float(engine["actual_rul"].iloc[0]),
                "lstm_predicted_rul": float(
                    engine["lstm_predicted_rul"].iloc[0]
                ),
                "lstm_absolute_error": float(
                    engine["lstm_absolute_error"].iloc[0]
                ),
                "observed_cycles": int(
                    engine["observed_cycles"].iloc[0]
                ),
                "most_unusual_trend_sensor": most_unusual["sensor"],
                "largest_slope_z_score": float(
                    abs(most_unusual["last_window_slope_z_score"])
                ),
                "sensors_above_2_std": int(
                    (
                        engine["last_window_slope_z_score"].abs() > 2
                    ).sum()
                ),
                "sensors_above_3_std": int(
                    (
                        engine["last_window_slope_z_score"].abs() > 3
                    ).sum()
                ),
            }
        )

    return pd.DataFrame(rows)


def plot_sensor_trajectories(
    test_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    train_means: pd.Series,
    train_stds: pd.Series,
) -> None:

    for engine_id in TARGET_ENGINES:

        engine_df = (
            test_df[test_df["unit_number"] == engine_id]
            .sort_values("cycle")
        )

        engine_comparison = comparison_df[
            comparison_df["unit_number"] == engine_id
        ]

        selected = (
            engine_comparison
            .assign(
                absolute_z=lambda frame:
                frame["last_window_slope_z_score"].abs()
            )
            .nlargest(TOP_SENSORS, "absolute_z")
        )

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(17, 9),
        )

        axes = axes.flatten()

        for axis, (_, row) in zip(axes, selected.iterrows()):

            sensor = row["sensor"]

            standardized_values = (
                engine_df[sensor] - train_means[sensor]
            ) / train_stds[sensor]

            axis.plot(
                engine_df["cycle"],
                standardized_values,
                linewidth=1.6,
                label="Engine sensor trend",
            )

            axis.axhline(
                0,
                linestyle="--",
                linewidth=1,
                label="Training mean",
            )

            axis.axhspan(
                -2,
                2,
                alpha=0.12,
                label="Training ±2 SD reference",
            )

            final_cycle = int(engine_df["cycle"].iloc[-1])
            window_start = final_cycle - WINDOW_SIZE + 1

            axis.axvspan(
                window_start,
                final_cycle,
                alpha=0.12,
                label="Final 30-cycle window",
            )

            axis.set_title(
                f"{sensor} | Trend z-score: "
                f"{row['last_window_slope_z_score']:.2f}"
            )

            axis.set_xlabel("Cycle")
            axis.set_ylabel("Standardised sensor value")
            axis.grid(alpha=0.25)

        axes[0].legend(fontsize=8)

        fig.suptitle(
            f"Engine {engine_id}: Standardised Sensor Trajectories"
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"engine_{engine_id}_degradation_patterns.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


def plot_trend_deviations(
    comparison_df: pd.DataFrame,
) -> None:

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(21, 6),
        sharey=True,
    )

    for axis, engine_id in zip(axes, TARGET_ENGINES):

        engine = comparison_df[
            comparison_df["unit_number"] == engine_id
        ].copy()

        engine = engine.sort_values(
            "last_window_slope_z_score"
        )

        axis.barh(
            engine["sensor"],
            engine["last_window_slope_z_score"],
        )

        axis.axvline(0, linestyle="--", linewidth=1)
        axis.axvline(2, linestyle=":", linewidth=1)
        axis.axvline(-2, linestyle=":", linewidth=1)

        axis.set_title(f"Engine {engine_id}")
        axis.set_xlabel("Slope z-score")
        axis.grid(axis="x", alpha=0.25)

    axes[0].set_ylabel("Sensor")

    fig.suptitle(
        "Final 30-Cycle Sensor Trend Deviation from Training Windows"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "sensor_trend_deviation_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("NASA FD001 TEMPORAL DEGRADATION PATTERN ANALYSIS")
    print("=" * 70)

    train_df, test_df, _ = load_fd001()

    validate_inputs(train_df, test_df)

    sensor_columns = get_sensor_columns(train_df)

    print(f"Training engines: {train_df['unit_number'].nunique()}")
    print(f"Test engines: {test_df['unit_number'].nunique()}")
    print(f"Selected engines: {TARGET_ENGINES}")
    print(f"Variable sensors: {len(sensor_columns)}")
    print(f"Analysis window: {WINDOW_SIZE} cycles")
    print(
        f"Training window stride: {TRAINING_WINDOW_STRIDE} cycles"
    )

    if not ERROR_FILE.exists():
        raise FileNotFoundError(
            f"Required error analysis file not found: {ERROR_FILE}"
        )

    error_df = pd.read_csv(ERROR_FILE)

    required_error_columns = {
        "unit_number",
        "actual_rul",
        "lstm_predicted",
        "lstm_absolute_error",
    }

    if not required_error_columns.issubset(error_df.columns):
        raise ValueError("Official error analysis file has invalid columns.")

    train_reference = extract_training_window_slopes(
        train_df,
        sensor_columns,
    )

    training_window_counts = {
        sensor: len(slopes)
        for sensor, slopes in train_reference.items()
    }

    print(
        "\nTraining reference windows per sensor:",
        min(training_window_counts.values()),
        "to",
        max(training_window_counts.values()),
    )

    train_means = train_df[sensor_columns].mean()
    train_stds = train_df[sensor_columns].std(ddof=0)

    comparison_df = compare_test_engines_with_training(
        test_df,
        train_reference,
        sensor_columns,
        error_df,
    )

    summary_df = build_engine_summary(comparison_df)

    comparison_df.to_csv(
        OUTPUT_DIR / "sensor_trend_comparison.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "engine_degradation_summary.csv",
        index=False,
    )

    top_deviations = (
        comparison_df.assign(
            absolute_slope_z=lambda frame:
            frame["last_window_slope_z_score"].abs()
        )
        .sort_values(
            ["unit_number", "absolute_slope_z"],
            ascending=[True, False],
        )
        .groupby("unit_number")
        .head(TOP_SENSORS)
    )

    top_deviations.to_csv(
        OUTPUT_DIR / "top_sensor_trend_deviations.csv",
        index=False,
    )

    plot_sensor_trajectories(
        test_df,
        comparison_df,
        train_means,
        train_stds,
    )

    plot_trend_deviations(comparison_df)

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "investigated_engines": TARGET_ENGINES,
        "window_size": WINDOW_SIZE,
        "training_window_stride": TRAINING_WINDOW_STRIDE,
        "training_reference": (
            "Sensor slope distributions calculated from "
            "30-cycle windows of training engines."
        ),
        "comparison_method": (
            "Each test engine's final 30-cycle sensor slope is "
            "compared with the corresponding training-window "
            "slope distribution."
        ),
        "limitations": [
            "Training windows overlap and are not independent samples.",
            "Reference slopes are pooled across operating conditions.",
            "Slope z-scores are descriptive, not causal evidence.",
            "The five engines were selected based on their observed "
            "official test prediction errors.",
            "Official RUL labels are not used in sensor calculations."
        ],
        "engine_summary": summary_df.to_dict(orient="records"),
    }

    with open(
        OUTPUT_DIR / "degradation_analysis_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nENGINE DEGRADATION SUMMARY")
    print(summary_df.round(3).to_string(index=False))

    print("\nTOP TEMPORAL SENSOR DEVIATIONS")

    for engine_id in TARGET_ENGINES:

        print(f"\nEngine {engine_id}")

        selected = (
            comparison_df[
                comparison_df["unit_number"] == engine_id
            ]
            .assign(
                absolute_z=lambda frame:
                frame["last_window_slope_z_score"].abs()
            )
            .nlargest(TOP_SENSORS, "absolute_z")
        )

        print(
            selected[
                [
                    "sensor",
                    "first_window_slope",
                    "last_window_slope",
                    "last_window_slope_z_score",
                    "training_slope_percentile",
                ]
            ].round(4).to_string(index=False)
        )

    print("\nSAVED OUTPUTS")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {path.name}")

    print("\nTemporal degradation analysis completed successfully.")


if __name__ == "__main__":
    main()
