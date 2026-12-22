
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
    / "worst_engine_investigation"
)

ERROR_ANALYSIS_FILE = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
    / "error_analysis"
    / "engine_level_error_analysis.csv"
)

# Engines selected from the official test error analysis.
TARGET_ENGINES = [67, 78, 8, 83, 9]

# Maximum number of unusual sensors to plot per engine.
TOP_SENSORS = 6


def validate_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:

    if train_df.empty or test_df.empty:
        raise ValueError("Training or test dataset is empty.")

    if "unit_number" not in train_df or "unit_number" not in test_df:
        raise ValueError("Missing unit_number column.")

    if "cycle" not in train_df or "cycle" not in test_df:
        raise ValueError("Missing cycle column.")

    missing_engines = set(TARGET_ENGINES) - set(test_df["unit_number"].unique())

    if missing_engines:
        raise ValueError(
            f"Selected engines are missing from test data: {missing_engines}"
        )


def get_sensor_columns(
    train_df: pd.DataFrame,
) -> list[str]:

    sensor_columns = [
        f"sensor_{i}" for i in range(1, 22)
        if f"sensor_{i}" in train_df.columns
    ]

    # Remove sensors with no variation in the training data.
    sensor_columns = [
        column
        for column in sensor_columns
        if train_df[column].std(ddof=0) > 0
    ]

    if not sensor_columns:
        raise ValueError("No variable sensor columns found.")

    return sensor_columns


def calculate_training_statistics(
    train_df: pd.DataFrame,
    sensor_columns: list[str],
) -> pd.DataFrame:

    statistics = pd.DataFrame(
        {
            "mean": train_df[sensor_columns].mean(),
            "std": train_df[sensor_columns].std(ddof=0),
            "minimum": train_df[sensor_columns].min(),
            "maximum": train_df[sensor_columns].max(),
        }
    )

    if (statistics["std"] <= 0).any():
        raise ValueError("A selected sensor has zero training variance.")

    return statistics


def load_error_information() -> pd.DataFrame:
    if not ERROR_ANALYSIS_FILE.exists():
        raise FileNotFoundError(
            f"Error analysis file not found: {ERROR_ANALYSIS_FILE}"
        )

    error_df = pd.read_csv(ERROR_ANALYSIS_FILE)

    required = {
        "unit_number",
        "actual_rul",
        "lstm_predicted",
        "lstm_residual",
        "lstm_absolute_error",
    }

    missing = required.difference(error_df.columns)

    if missing:
        raise ValueError(
            f"Error analysis file is missing columns: {sorted(missing)}"
        )

    return error_df


def calculate_engine_diagnostics(
    test_df: pd.DataFrame,
    statistics: pd.DataFrame,
    sensor_columns: list[str],
    error_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    summary_rows = []
    sensor_rows = []

    for engine_id in TARGET_ENGINES:
        engine_data = (
            test_df[test_df["unit_number"] == engine_id]
            .sort_values("cycle")
            .copy()
        )

        final_row = engine_data.iloc[-1]

        engine_error = error_df[
            error_df["unit_number"] == engine_id
        ]

        if len(engine_error) != 1:
            raise ValueError(
                f"Expected exactly one error record for engine {engine_id}."
            )

        error_record = engine_error.iloc[0]

        engine_sensor_zscores = []

        for sensor in sensor_columns:
            mean = statistics.loc[sensor, "mean"]
            std = statistics.loc[sensor, "std"]

            final_value = float(final_row[sensor])
            z_score = (final_value - mean) / std

            engine_sensor_zscores.append(
                {
                    "unit_number": engine_id,
                    "sensor": sensor,
                    "final_cycle": int(final_row["cycle"]),
                    "final_value": final_value,
                    "training_mean": float(mean),
                    "training_std": float(std),
                    "final_z_score": float(z_score),
                    "absolute_z_score": float(abs(z_score)),
                }
            )

        engine_sensor_df = pd.DataFrame(engine_sensor_zscores)

        engine_sensor_df = engine_sensor_df.sort_values(
            "absolute_z_score",
            ascending=False,
        )

        sensor_rows.extend(engine_sensor_df.to_dict(orient="records"))

        summary_rows.append(
            {
                "unit_number": engine_id,
                "observed_cycles": len(engine_data),
                "final_observed_cycle": int(final_row["cycle"]),
                "actual_rul": float(error_record["actual_rul"]),
                "lstm_predicted_rul": float(
                    error_record["lstm_predicted"]
                ),
                "lstm_error": float(error_record["lstm_residual"]),
                "lstm_absolute_error": float(
                    error_record["lstm_absolute_error"]
                ),
                "most_unusual_sensor": engine_sensor_df.iloc[0]["sensor"],
                "largest_absolute_z_score": float(
                    engine_sensor_df.iloc[0]["absolute_z_score"]
                ),
                "sensors_above_2_std": int(
                    (engine_sensor_df["absolute_z_score"] > 2).sum()
                ),
                "sensors_above_3_std": int(
                    (engine_sensor_df["absolute_z_score"] > 3).sum()
                ),
            }
        )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(sensor_rows),
    )


def plot_engine_sensor_trajectories(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    statistics: pd.DataFrame,
    sensor_columns: list[str],
    sensor_diagnostics: pd.DataFrame,
    error_df: pd.DataFrame,
) -> None:

    for engine_id in TARGET_ENGINES:
        engine_data = (
            test_df[test_df["unit_number"] == engine_id]
            .sort_values("cycle")
            .copy()
        )

        engine_error = error_df[
            error_df["unit_number"] == engine_id
        ].iloc[0]

        selected_sensors = (
            sensor_diagnostics[
                sensor_diagnostics["unit_number"] == engine_id
            ]
            .nlargest(TOP_SENSORS, "absolute_z_score")["sensor"]
            .tolist()
        )

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(17, 9),
        )

        axes = axes.flatten()

        for axis, sensor in zip(axes, selected_sensors):
            mean = statistics.loc[sensor, "mean"]
            std = statistics.loc[sensor, "std"]

            cycles = engine_data["cycle"]
            values = engine_data[sensor]

            axis.axhspan(
                mean - 2 * std,
                mean + 2 * std,
                alpha=0.15,
                label="Training mean ± 2 SD",
            )

            axis.axhline(
                mean,
                linestyle="--",
                linewidth=1.2,
                label="Training mean",
            )

            axis.plot(
                cycles,
                values,
                linewidth=1.6,
                marker=".",
                markersize=3,
                label=f"Engine {engine_id}",
            )

            final_value = float(values.iloc[-1])

            axis.scatter(
                [cycles.iloc[-1]],
                [final_value],
                marker="X",
                s=70,
                zorder=5,
            )

            z_score = (
                final_value - mean
            ) / std

            axis.set_title(
                f"{sensor} | Final z-score: {z_score:.2f}"
            )

            axis.set_xlabel("Engine cycle")
            axis.set_ylabel("Sensor value")
            axis.grid(alpha=0.25)

        axes[0].legend(fontsize=8)

        fig.suptitle(
            f"Engine {engine_id} – Sensor Trajectories\n"
            f"Actual RUL: {engine_error['actual_rul']:.0f} | "
            f"LSTM RUL: {engine_error['lstm_predicted']:.2f} | "
            f"Absolute error: {engine_error['lstm_absolute_error']:.2f}",
            fontsize=13,
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"engine_{engine_id}_sensor_trajectories.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


def create_error_vs_sensor_plot(
    summary_df: pd.DataFrame,
) -> None:

    fig, axis = plt.subplots(figsize=(9, 6))

    scatter = axis.scatter(
        summary_df["largest_absolute_z_score"],
        summary_df["lstm_absolute_error"],
        s=100,
    )

    for _, row in summary_df.iterrows():
        axis.annotate(
            f"Engine {int(row['unit_number'])}",
            (
                row["largest_absolute_z_score"],
                row["lstm_absolute_error"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    axis.set_title(
        "LSTM Prediction Error vs Largest Sensor Deviation"
    )
    axis.set_xlabel("Largest absolute final sensor z-score")
    axis.set_ylabel("LSTM absolute RUL prediction error")
    axis.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "error_vs_sensor_deviation.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("INVESTIGATING WORST-PERFORMING FD001 TEST ENGINES")
    print("=" * 65)

    train_df, test_df, _ = load_fd001()

    validate_data(train_df, test_df)

    print(f"Training rows: {len(train_df):,}")
    print(f"Official test rows: {len(test_df):,}")
    print(f"Selected engines: {TARGET_ENGINES}")

    sensor_columns = get_sensor_columns(train_df)

    print(f"Variable sensors selected: {len(sensor_columns)}")

    statistics = calculate_training_statistics(
        train_df,
        sensor_columns,
    )

    error_df = load_error_information()

    (
        summary_df,
        sensor_diagnostics,
    ) = calculate_engine_diagnostics(
        test_df,
        statistics,
        sensor_columns,
        error_df,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "worst_engine_summary.csv",
        index=False,
    )

    sensor_diagnostics.to_csv(
        OUTPUT_DIR / "engine_sensor_deviations.csv",
        index=False,
    )

    plot_engine_sensor_trajectories(
        train_df,
        test_df,
        statistics,
        sensor_columns,
        sensor_diagnostics,
        error_df,
    )

    create_error_vs_sensor_plot(summary_df)

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "investigated_engines": TARGET_ENGINES,
        "sensor_reference": (
            "Training-set sensor means and standard deviations "
            "calculated across all training observations."
        ),
        "interpretation_note": (
            "Final sensor z-scores describe deviations from the "
            "overall training distribution. They are descriptive "
            "comparisons, not proof of anomalies or causes of "
            "prediction errors."
        ),
        "engine_results": summary_df.to_dict(orient="records"),
    }

    with open(
        OUTPUT_DIR / "investigation_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nWORST ENGINE SUMMARY")
    print(summary_df.round(3).to_string(index=False))

    print("\nTOP SENSOR DEVIATIONS PER ENGINE")

    for engine_id in TARGET_ENGINES:
        print(f"\nEngine {engine_id}")

        top = (
            sensor_diagnostics[
                sensor_diagnostics["unit_number"] == engine_id
            ]
            .nlargest(5, "absolute_z_score")
        )

        print(
            top[
                [
                    "sensor",
                    "final_value",
                    "training_mean",
                    "final_z_score",
                ]
            ].round(3).to_string(index=False)
        )

    print("\nSAVED OUTPUTS")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {path.name}")

    print("\nWorst-engine investigation completed successfully.")


if __name__ == "__main__":
    main()
