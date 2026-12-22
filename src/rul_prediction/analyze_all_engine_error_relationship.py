
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.data.load_nasa import load_fd001


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "experiments" / "official_test_fd001"

PREDICTION_FILE = BASE_DIR / "official_test_predictions.csv"

OUTPUT_DIR = BASE_DIR / "all_engine_error_relationship"

WINDOW_SIZE = 30
TOP_K = 3
MIN_SLOPE_REFERENCES = 10
EPSILON = 1e-12

DIFFICULT_ENGINES = [67, 78, 8, 83, 9]


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_prediction_data() -> pd.DataFrame:

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTION_FILE}"
        )

    predictions = pd.read_csv(PREDICTION_FILE)

    required_columns = {
        "unit_number",
        "actual_rul",
        "lstm_predicted",
    }

    missing = required_columns - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Missing required prediction columns: {sorted(missing)}"
        )

    result = predictions[
        ["unit_number", "actual_rul", "lstm_predicted"]
    ].copy()

    result.columns = [
        "unit_number",
        "actual_rul",
        "lstm_prediction",
    ]

    for column in result.columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

    if result["unit_number"].duplicated().any():
        raise ValueError("Duplicate engine IDs in prediction file.")

    if not np.isfinite(
        result[["actual_rul", "lstm_prediction"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Missing or non-finite prediction values found.")

    result["unit_number"] = result["unit_number"].astype(int)

    result["absolute_error"] = (
        result["lstm_prediction"] - result["actual_rul"]
    ).abs()

    result["signed_error"] = (
        result["lstm_prediction"] - result["actual_rul"]
    )

    return result.sort_values("unit_number").reset_index(drop=True)


# ============================================================
# SENSOR SELECTION
# ============================================================

def get_variable_sensors(train_df: pd.DataFrame) -> list[str]:

    sensors = [
        f"sensor_{i}"
        for i in range(1, 22)
        if f"sensor_{i}" in train_df.columns
    ]

    sensors = [
        sensor
        for sensor in sensors
        if train_df[sensor].std(ddof=0) > EPSILON
    ]

    if not sensors:
        raise ValueError("No variable sensor columns found.")

    return sensors


# ============================================================
# ENGINE DATA PREPARATION
# ============================================================

def get_engine_prefix(
    dataframe: pd.DataFrame,
    engine_id: int,
    required_cycles: int,
) -> pd.DataFrame | None:

    engine = (
        dataframe[dataframe["unit_number"] == engine_id]
        .sort_values("cycle")
    )

    if len(engine) < required_cycles:
        return None

    prefix = engine.iloc[:required_cycles].copy()

    expected_cycles = np.arange(1, required_cycles + 1)

    if not np.array_equal(
        prefix["cycle"].to_numpy(),
        expected_cycles,
    ):
        raise ValueError(
            f"Engine {engine_id} has unexpected cycle ordering."
        )

    return prefix


# ============================================================
# SENSOR SLOPE CALCULATION
# ============================================================

def calculate_sensor_slopes(
    dataframe: pd.DataFrame,
    sensors: list[str],
) -> dict[str, float]:

    window = (
        dataframe
        .sort_values("cycle")
        .tail(WINDOW_SIZE)
    )

    if len(window) != WINDOW_SIZE:
        raise ValueError(
            "Insufficient observations for slope calculation."
        )

    x = window["cycle"].to_numpy(dtype=float)

    results = {}

    for sensor in sensors:

        values = window[sensor].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in {sensor}.")

        results[sensor] = float(
            np.polyfit(x, values, deg=1)[0]
        )

    return results


# ============================================================
# TRAJECTORY DISTANCE
# ============================================================

def calculate_trajectory_distance(
    test_engine: pd.DataFrame,
    training_engine: pd.DataFrame,
    sensors: list[str],
    training_means: pd.Series,
    training_stds: pd.Series,
) -> float:

    test_window = (
        test_engine
        .sort_values("cycle")
        .tail(WINDOW_SIZE)
    )

    training_window = (
        training_engine
        .sort_values("cycle")
        .tail(WINDOW_SIZE)
    )

    if (
        len(test_window) != WINDOW_SIZE
        or len(training_window) != WINDOW_SIZE
    ):
        raise ValueError(
            "Incomplete trajectory comparison window."
        )

    test_values = test_window[sensors].to_numpy(dtype=float)

    training_values = training_window[sensors].to_numpy(dtype=float)

    means = training_means[sensors].to_numpy(dtype=float)

    stds = training_stds[sensors].to_numpy(dtype=float)

    safe_stds = np.where(stds < EPSILON, 1.0, stds)

    test_scaled = (test_values - means) / safe_stds

    training_scaled = (training_values - means) / safe_stds

    return float(
        np.sqrt(
            np.mean((test_scaled - training_scaled) ** 2)
        )
    )


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def calculate_correlation(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str,
) -> dict:

    subset = dataframe[
        [x_column, y_column]
    ].replace([np.inf, -np.inf], np.nan).dropna()

    x = subset[x_column].to_numpy(dtype=float)

    y = subset[y_column].to_numpy(dtype=float)

    if (
        len(subset) < 3
        or np.std(x) < EPSILON
        or np.std(y) < EPSILON
    ):
        return {
            "pearson_r": None,
            "pearson_p_value": None,
            "spearman_rho": None,
            "spearman_p_value": None,
            "sample_size": len(subset),
        }

    pearson = pearsonr(x, y)

    spearman = spearmanr(x, y)

    return {
        "pearson_r": float(pearson.statistic),
        "pearson_p_value": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p_value": float(spearman.pvalue),
        "sample_size": len(subset),
    }


# ============================================================
# VISUALISATION
# ============================================================

def save_scatter_plot(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    filename: str,
    x_label: str,
) -> None:

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        dataframe[x_column],
        dataframe[y_column],
        alpha=0.75,
    )

    difficult = dataframe[
        dataframe["unit_number"].isin(DIFFICULT_ENGINES)
    ]

    for _, row in difficult.iterrows():

        if pd.isna(row[x_column]) or pd.isna(row[y_column]):
            continue

        ax.annotate(
            str(int(row["unit_number"])),
            (row[x_column], row[y_column]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel(x_label)

    ax.set_ylabel(
        "LSTM absolute RUL prediction error (cycles)"
    )

    ax.set_title(title)

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("ALL 100 FD001 ENGINES: SENSOR DISTANCE VS LSTM ERROR")
    print("=" * 75)

    # --------------------------------------------------------
    # Load datasets and predictions.
    # --------------------------------------------------------

    train_df, test_df, _ = load_fd001()

    predictions = load_prediction_data()

    if len(predictions) != 100:
        raise ValueError(
            f"Expected 100 predictions, received {len(predictions)}."
        )

    test_ids = set(test_df["unit_number"].unique())

    prediction_ids = set(predictions["unit_number"].unique())

    if test_ids != prediction_ids:
        raise ValueError(
            "Prediction engine IDs do not match "
            "the official FD001 test engines."
        )

    sensors = get_variable_sensors(train_df)

    training_means = train_df[sensors].mean()

    training_stds = train_df[sensors].std(ddof=0)

    training_ids = sorted(train_df["unit_number"].unique())

    print(f"\nTraining engines: {len(training_ids)}")
    print(f"Test engines: {test_df['unit_number'].nunique()}")
    print(f"Variable sensors: {len(sensors)}")
    print(f"Trajectory window: {WINDOW_SIZE} cycles")

    print("\nUsing clipped predictions from column: lstm_predicted")

    print(
        f"Minimum references for slope z-scores: "
        f"{MIN_SLOPE_REFERENCES}"
    )

    engine_rows = []

    sensor_rows = []

    insufficient_reference_engines = []

    # --------------------------------------------------------
    # Process all 100 test engines.
    # --------------------------------------------------------

    for _, prediction in predictions.iterrows():

        engine_id = int(prediction["unit_number"])

        test_engine = (
            test_df[test_df["unit_number"] == engine_id]
            .sort_values("cycle")
            .copy()
        )

        observed_cycles = len(test_engine)

        if observed_cycles < WINDOW_SIZE:
            raise ValueError(
                f"Engine {engine_id} has fewer than "
                f"{WINDOW_SIZE} observed cycles."
            )

        test_slopes = calculate_sensor_slopes(
            test_engine,
            sensors,
        )

        # Find every training engine with enough observations.
        eligible_training = []

        for training_id in training_ids:

            prefix = get_engine_prefix(
                train_df,
                int(training_id),
                observed_cycles,
            )

            if prefix is not None:
                eligible_training.append(
                    (int(training_id), prefix)
                )

        reference_count = len(eligible_training)

        if reference_count == 0:

            insufficient_reference_engines.append(engine_id)

            print(
                f"WARNING: Engine {engine_id} has no eligible "
                "training references. Distance and slope metrics "
                "will be unavailable."
            )

        elif reference_count < MIN_SLOPE_REFERENCES:

            insufficient_reference_engines.append(engine_id)

            print(
                f"WARNING: Engine {engine_id} has only "
                f"{reference_count} training references. "
                "Using them for trajectory distances, but "
                "not for slope z-scores."
            )

        distances = []

        reference_slopes = {
            sensor: []
            for sensor in sensors
        }

        # ----------------------------------------------------
        # Compare with available training engines.
        # ----------------------------------------------------

        for training_id, training_prefix in eligible_training:

            distance = calculate_trajectory_distance(
                test_engine,
                training_prefix,
                sensors,
                training_means,
                training_stds,
            )

            distances.append(
                (training_id, distance)
            )

            # Calculate reference slopes only when there are
            # enough references for the intended z-score analysis.
            if reference_count >= MIN_SLOPE_REFERENCES:

                training_slopes = calculate_sensor_slopes(
                    training_prefix,
                    sensors,
                )

                for sensor in sensors:

                    reference_slopes[sensor].append(
                        training_slopes[sensor]
                    )

        distances.sort(key=lambda item: item[1])

        distance_values = np.array(
            [distance for _, distance in distances],
            dtype=float,
        )

        # ----------------------------------------------------
        # Trajectory distance metrics.
        # ----------------------------------------------------

        if reference_count > 0:

            mean_population_distance = float(
                distance_values.mean()
            )

            median_population_distance = float(
                np.median(distance_values)
            )

            nearest_three = distances[:TOP_K]

            nearest_three_mean = float(
                np.mean(
                    [distance for _, distance in nearest_three]
                )
            )

            nearest_training_engine = int(
                nearest_three[0][0]
            )

            nearest_training_distance = float(
                nearest_three[0][1]
            )

        else:

            mean_population_distance = np.nan

            median_population_distance = np.nan

            nearest_three_mean = np.nan

            nearest_training_engine = np.nan

            nearest_training_distance = np.nan

        # ----------------------------------------------------
        # Sensor slope deviations.
        # ----------------------------------------------------

        slope_z_scores = []

        for sensor in sensors:

            reference = np.asarray(
                reference_slopes[sensor],
                dtype=float,
            )

            reference_mean = np.nan

            reference_std = np.nan

            z_score = np.nan

            if reference_count >= MIN_SLOPE_REFERENCES:

                reference_mean = float(reference.mean())

                reference_std = float(
                    reference.std(ddof=0)
                )

                if reference_std >= EPSILON:

                    z_score = (
                        test_slopes[sensor] - reference_mean
                    ) / reference_std

                    if np.isfinite(z_score):
                        slope_z_scores.append(abs(float(z_score)))

            sensor_rows.append(
                {
                    "unit_number": engine_id,
                    "sensor": sensor,
                    "test_slope": test_slopes[sensor],
                    "training_slope_mean": reference_mean,
                    "training_slope_std": reference_std,
                    "slope_z_score": (
                        float(z_score)
                        if np.isfinite(z_score)
                        else np.nan
                    ),
                    "slope_reference_count": (
                        reference_count
                        if reference_count >= MIN_SLOPE_REFERENCES
                        else 0
                    ),
                }
            )

        if slope_z_scores:

            mean_absolute_slope_z = float(
                np.mean(slope_z_scores)
            )

            max_absolute_slope_z = float(
                np.max(slope_z_scores)
            )

        else:

            mean_absolute_slope_z = np.nan

            max_absolute_slope_z = np.nan

        # ----------------------------------------------------
        # Store engine-level results.
        # ----------------------------------------------------

        engine_result = {
            "unit_number": engine_id,
            "observed_cycles": observed_cycles,
            "actual_rul": float(prediction["actual_rul"]),
            "lstm_prediction": float(prediction["lstm_prediction"]),
            "absolute_error": float(prediction["absolute_error"]),
            "signed_error": float(prediction["signed_error"]),
            "eligible_training_engines": reference_count,
            "slope_reference_sufficient": (
                reference_count >= MIN_SLOPE_REFERENCES
            ),
            "mean_population_trajectory_rmse": (
                mean_population_distance
            ),
            "median_population_trajectory_rmse": (
                median_population_distance
            ),
            "nearest_training_engine": nearest_training_engine,
            "nearest_training_distance": nearest_training_distance,
            "mean_nearest_three_distance": nearest_three_mean,
            "mean_absolute_sensor_slope_z": mean_absolute_slope_z,
            "maximum_absolute_sensor_slope_z": max_absolute_slope_z,
        }

        engine_rows.append(engine_result)

        if engine_id in DIFFICULT_ENGINES:

            print(
                f"Engine {engine_id}: "
                f"error={engine_result['absolute_error']:.3f}, "
                f"references={reference_count}, "
                f"mean trajectory RMSE="
                f"{mean_population_distance:.4f}, "
                f"mean |slope z|="
                f"{mean_absolute_slope_z:.4f}"
            )

    # --------------------------------------------------------
    # Build result tables.
    # --------------------------------------------------------

    engine_df = pd.DataFrame(engine_rows)

    sensor_df = pd.DataFrame(sensor_rows)

    engine_df.to_csv(
        OUTPUT_DIR / "all_engine_sensor_error_metrics.csv",
        index=False,
    )

    sensor_df.to_csv(
        OUTPUT_DIR / "all_engine_sensor_slopes.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Correlation analysis.
    # --------------------------------------------------------

    relationship_columns = {
        "Population trajectory RMSE":
            "mean_population_trajectory_rmse",

        "Nearest three trajectory RMSE":
            "mean_nearest_three_distance",

        "Mean absolute sensor slope z-score":
            "mean_absolute_sensor_slope_z",

        "Maximum absolute sensor slope z-score":
            "maximum_absolute_sensor_slope_z",

        "Median population trajectory RMSE":
            "median_population_trajectory_rmse",
    }

    correlation_results = {}

    for label, column in relationship_columns.items():

        correlation_results[label] = calculate_correlation(
            engine_df,
            column,
            "absolute_error",
        )

    correlation_df = pd.DataFrame(
        [
            {
                "relationship": label,
                **values,
            }
            for label, values in correlation_results.items()
        ]
    )

    correlation_df.to_csv(
        OUTPUT_DIR / "sensor_error_correlations.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Scatter plots.
    # --------------------------------------------------------

    plot_definitions = [
        (
            "mean_population_trajectory_rmse",
            "Population Trajectory Distance vs LSTM Error",
            "population_distance_vs_lstm_error.png",
            "Mean trajectory RMSE against eligible training engines",
        ),
        (
            "mean_nearest_three_distance",
            "Nearest-Three Trajectory Distance vs LSTM Error",
            "nearest_three_distance_vs_lstm_error.png",
            "Mean RMSE against available nearest training engines",
        ),
        (
            "mean_absolute_sensor_slope_z",
            "Sensor Slope Unusualness vs LSTM Error",
            "sensor_slope_anomaly_vs_lstm_error.png",
            "Mean absolute sensor slope z-score",
        ),
        (
            "maximum_absolute_sensor_slope_z",
            "Maximum Sensor Slope Deviation vs LSTM Error",
            "maximum_sensor_slope_anomaly_vs_lstm_error.png",
            "Maximum absolute sensor slope z-score",
        ),
    ]

    for (
        x_column,
        title,
        filename,
        x_label,
    ) in plot_definitions:

        save_scatter_plot(
            engine_df,
            x_column,
            "absolute_error",
            title,
            filename,
            x_label,
        )

    # --------------------------------------------------------
    # JSON research report.
    # --------------------------------------------------------

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "number_of_test_engines": len(engine_df),
        "number_of_engines_with_trajectory_references": int(
            engine_df["eligible_training_engines"].gt(0).sum()
        ),
        "number_of_engines_with_insufficient_references": len(
            insufficient_reference_engines
        ),
        "insufficient_reference_engine_ids": (
            insufficient_reference_engines
        ),
        "minimum_references_for_slope_z_scores": (
            MIN_SLOPE_REFERENCES
        ),
        "trajectory_window_cycles": WINDOW_SIZE,
        "number_of_variable_sensors": len(sensors),
        "sensor_features": sensors,
        "prediction_column": "lstm_predicted",
        "prediction_policy": (
            "Clipped LSTM predictions, consistent with "
            "official test evaluation."
        ),
        "method": (
            "For each test engine, compare its final 30 observed "
            "cycles with all available training-engine prefixes "
            "ending at the same observed-cycle endpoint. "
            "Calculate standardised trajectory RMSE. Calculate "
            "sensor slope z-scores only when at least 10 training "
            "references are available."
        ),
        "correlations_with_absolute_lstm_error": correlation_results,
        "limitations": [
            "This is an observational analysis of one dataset.",
            "Correlation does not establish causality.",
            "Training engines are truncated to matching cycle "
            "endpoints, but their degradation stages may differ.",
            "The same test set was used for model evaluation and "
            "this post-hoc error analysis.",
            "Sensor slope scores summarise the final 30-cycle "
            "window and do not capture every temporal pattern.",
            "Slope z-scores are omitted when fewer than 10 "
            "training references are available.",
            "Operating settings and degradation-stage differences "
            "may influence trajectory comparisons.",
            "The analysis does not prove that sensor differences "
            "caused individual model errors.",
        ],
    }

    with open(
        OUTPUT_DIR / "all_engine_relationship_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    # --------------------------------------------------------
    # Print final results.
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("REFERENCE COVERAGE")
    print("=" * 75)

    print(f"Total test engines: {len(engine_df)}")

    print(
        "Engines with trajectory references: "
        f"{engine_df['eligible_training_engines'].gt(0).sum()}"
    )

    print(
        "Engines with at least "
        f"{MIN_SLOPE_REFERENCES} slope references: "
        f"{engine_df['slope_reference_sufficient'].sum()}"
    )

    print(
        "Engines with fewer than "
        f"{MIN_SLOPE_REFERENCES} references: "
        f"{len(insufficient_reference_engines)}"
    )

    print("\n" + "=" * 75)
    print("CORRELATION RESULTS")
    print("=" * 75)

    print(correlation_df.round(5).to_string(index=False))

    print("\nENGINE ERROR SUMMARY")

    print(
        engine_df[
            [
                "unit_number",
                "absolute_error",
                "eligible_training_engines",
                "mean_population_trajectory_rmse",
                "mean_absolute_sensor_slope_z",
            ]
        ]
        .sort_values(
            "absolute_error",
            ascending=False,
        )
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\nOUTPUT FILES")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {path.name}")

    print(
        "\nAll-engine relationship analysis "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
