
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
    / "engine_trajectory_comparison"
)

TREND_FILE = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
    / "degradation_pattern_analysis"
    / "sensor_trend_comparison.csv"
)

TARGET_ENGINES = [67, 78, 8, 83, 9]

NUMBER_OF_MATCHES = 3

SETTING_COLUMNS = [
    "setting_1",
    "setting_2",
    "setting_3",
]


def validate_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:

    required = {
        "unit_number",
        "cycle",
        *SETTING_COLUMNS,
    }

    if not required.issubset(train_df.columns):
        raise ValueError("Training data is missing required columns.")

    if not required.issubset(test_df.columns):
        raise ValueError("Test data is missing required columns.")

    if train_df.empty or test_df.empty:
        raise ValueError("Training or test data is empty.")

    if train_df.duplicated(["unit_number", "cycle"]).any():
        raise ValueError("Duplicate training engine-cycle records found.")

    if test_df.duplicated(["unit_number", "cycle"]).any():
        raise ValueError("Duplicate test engine-cycle records found.")

    missing = (
        set(TARGET_ENGINES)
        - set(test_df["unit_number"].unique())
    )

    if missing:
        raise ValueError(
            f"Selected test engines are missing: {sorted(missing)}"
        )


def get_sensor_columns(
    train_df: pd.DataFrame,
) -> list[str]:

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


def load_selected_sensors() -> dict[int, list[str]]:
    """
    Select the six most unusual temporal-trend sensors
    for each test engine using the previous analysis output.
    """

    if not TREND_FILE.exists():
        raise FileNotFoundError(
            f"Temporal trend file not found: {TREND_FILE}"
        )

    trend_df = pd.read_csv(TREND_FILE)

    required = {
        "unit_number",
        "sensor",
        "last_window_slope_z_score",
    }

    if not required.issubset(trend_df.columns):
        raise ValueError(
            "Temporal trend file does not have the expected columns."
        )

    selected = {}

    for engine_id in TARGET_ENGINES:

        engine = trend_df[
            trend_df["unit_number"] == engine_id
        ].copy()

        if engine.empty:
            raise ValueError(
                f"No temporal trend data found for engine {engine_id}."
            )

        engine["absolute_z"] = (
            engine["last_window_slope_z_score"].abs()
        )

        sensors = (
            engine.nlargest(6, "absolute_z")["sensor"]
            .tolist()
        )

        selected[engine_id] = sensors

    return selected


def make_setting_profile(
    engine_df: pd.DataFrame,
    setting_columns: list[str],
) -> dict[str, float]:
    """
    Describe the operating-setting profile over the
    first N observed cycles.
    """

    profile = {}

    for setting in setting_columns:
        values = engine_df[setting].to_numpy(dtype=float)

        profile[f"{setting}_mean"] = float(values.mean())
        profile[f"{setting}_std"] = float(values.std(ddof=0))

    return profile


def build_training_profiles(
    train_df: pd.DataFrame,
    required_cycles: int,
    setting_columns: list[str],
) -> pd.DataFrame:
    """
    Calculate setting profiles for training engines
    with enough observations to match the test prefix.
    """

    rows = []

    for engine_id, engine_df in train_df.groupby(
        "unit_number",
        sort=True,
    ):

        engine_df = engine_df.sort_values("cycle")

        if len(engine_df) < required_cycles:
            continue

        prefix = engine_df.iloc[:required_cycles]

        if not np.array_equal(
            prefix["cycle"].to_numpy(),
            np.arange(
                int(prefix["cycle"].iloc[0]),
                int(prefix["cycle"].iloc[0]) + required_cycles,
            ),
        ):
            continue

        profile = make_setting_profile(
            prefix,
            setting_columns,
        )

        rows.append(
            {
                "unit_number": int(engine_id),
                "available_cycles": len(engine_df),
                **profile,
            }
        )

    if not rows:
        raise ValueError(
            f"No training engines have {required_cycles} usable cycles."
        )

    return pd.DataFrame(rows)


def find_similar_training_engines(
    train_df: pd.DataFrame,
    test_engine_df: pd.DataFrame,
    setting_columns: list[str],
) -> pd.DataFrame:
    """
    Find training engines with similar operating-setting profiles.

    Matching uses only setting means and standard deviations.
    Sensor measurements and RUL labels are not used to select matches.
    """

    required_cycles = len(test_engine_df)

    training_profiles = build_training_profiles(
        train_df,
        required_cycles,
        setting_columns,
    )

    test_prefix = test_engine_df.sort_values("cycle").iloc[
        :required_cycles
    ]

    test_profile = make_setting_profile(
        test_prefix,
        setting_columns,
    )

    feature_columns = [
        column
        for column in training_profiles.columns
        if column.endswith("_mean") or column.endswith("_std")
    ]

    training_matrix = training_profiles[
        feature_columns
    ].to_numpy(dtype=float)

    test_vector = np.array(
        [test_profile[column] for column in feature_columns],
        dtype=float,
    )

    # Standardise the matching features using training engines only.
    feature_means = training_matrix.mean(axis=0)
    feature_stds = training_matrix.std(axis=0, ddof=0)

    usable_features = feature_stds > 1e-12

    if not usable_features.any():
        raise ValueError(
            "Operating-setting profiles have no variable features."
        )

    training_scaled = (
        training_matrix[:, usable_features]
        - feature_means[usable_features]
    ) / feature_stds[usable_features]

    test_scaled = (
        test_vector[usable_features]
        - feature_means[usable_features]
    ) / feature_stds[usable_features]

    distances = np.sqrt(
        np.sum(
            (training_scaled - test_scaled) ** 2,
            axis=1,
        )
    )

    results = training_profiles.copy()
    results["setting_distance"] = distances

    results = results.sort_values(
        "setting_distance",
        ascending=True,
    ).head(NUMBER_OF_MATCHES)

    results["test_engine"] = int(
        test_engine_df["unit_number"].iloc[0]
    )

    results["matched_prefix_cycles"] = required_cycles

    return results.reset_index(drop=True)


def standardise_sensors(
    dataframe: pd.DataFrame,
    sensor_columns: list[str],
    training_means: pd.Series,
    training_stds: pd.Series,
) -> pd.DataFrame:

    result = dataframe[["cycle"]].copy()

    for sensor in sensor_columns:
        result[sensor] = (
            dataframe[sensor] - training_means[sensor]
        ) / training_stds[sensor]

    return result


def create_engine_comparison_plot(
    engine_id: int,
    test_engine_df: pd.DataFrame,
    matched_engine_ids: list[int],
    train_df: pd.DataFrame,
    selected_sensors: list[str],
    training_means: pd.Series,
    training_stds: pd.Series,
) -> None:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10),
    )

    axes = axes.flatten()

    test_engine_df = test_engine_df.sort_values("cycle")

    for axis, sensor in zip(axes, selected_sensors):

        # Plot the selected test engine.
        test_scaled = standardise_sensors(
            test_engine_df,
            [sensor],
            training_means,
            training_stds,
        )

        axis.plot(
            test_scaled["cycle"],
            test_scaled[sensor],
            linewidth=2.2,
            label=f"Test engine {engine_id}",
        )

        # Plot the three matched training engines.
        for matched_id in matched_engine_ids:

            reference = (
                train_df[
                    train_df["unit_number"] == matched_id
                ]
                .sort_values("cycle")
                .iloc[:len(test_engine_df)]
            )

            reference_scaled = standardise_sensors(
                reference,
                [sensor],
                training_means,
                training_stds,
            )

            axis.plot(
                reference_scaled["cycle"],
                reference_scaled[sensor],
                linewidth=1.2,
                alpha=0.8,
                linestyle="--",
                label=f"Training engine {matched_id}",
            )

        axis.axhline(
            0,
            linestyle=":",
            linewidth=1,
        )

        axis.set_title(sensor)
        axis.set_xlabel("Cycle")
        axis.set_ylabel("Standardised sensor value")
        axis.grid(alpha=0.25)

    axes[0].legend(fontsize=8)

    fig.suptitle(
        f"Test Engine {engine_id} vs Similar Training Engines\n"
        f"Comparison over first {len(test_engine_df)} cycles"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"engine_{engine_id}_trajectory_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("NASA FD001: COMPARABLE ENGINE TRAJECTORY ANALYSIS")
    print("=" * 70)

    train_df, test_df, _ = load_fd001()

    validate_data(train_df, test_df)

    sensor_columns = get_sensor_columns(train_df)

    selected_sensors = load_selected_sensors()

    # Remove constant setting columns from the matching procedure.
    setting_columns = [
        column
        for column in SETTING_COLUMNS
        if train_df[column].std(ddof=0) > 0
    ]

    if not setting_columns:
        raise ValueError(
            "No variable operating-setting columns available."
        )

    print(f"Training engines: {train_df['unit_number'].nunique()}")
    print(f"Test engines: {test_df['unit_number'].nunique()}")
    print(f"Variable sensors: {len(sensor_columns)}")
    print(f"Matching settings: {setting_columns}")
    print(f"Selected test engines: {TARGET_ENGINES}")
    print(f"Training matches per test engine: {NUMBER_OF_MATCHES}")

    training_means = train_df[sensor_columns].mean()
    training_stds = train_df[sensor_columns].std(ddof=0)

    all_matches = []

    for engine_id in TARGET_ENGINES:

        test_engine_df = (
            test_df[
                test_df["unit_number"] == engine_id
            ]
            .sort_values("cycle")
            .copy()
        )

        matches = find_similar_training_engines(
            train_df,
            test_engine_df,
            setting_columns,
        )

        matched_ids = (
            matches["unit_number"].astype(int).tolist()
        )

        all_matches.append(matches)

        print(f"\nTEST ENGINE {engine_id}")
        print(f"Observed cycles: {len(test_engine_df)}")
        print(f"Matched training engines: {matched_ids}")

        print(
            matches[
                [
                    "unit_number",
                    "available_cycles",
                    "matched_prefix_cycles",
                    "setting_distance",
                ]
            ].round(4).to_string(index=False)
        )

        create_engine_comparison_plot(
            engine_id,
            test_engine_df,
            matched_ids,
            train_df,
            selected_sensors[engine_id],
            training_means,
            training_stds,
        )

    match_df = pd.concat(
        all_matches,
        ignore_index=True,
    )

    match_df.to_csv(
        OUTPUT_DIR / "matched_training_engines.csv",
        index=False,
    )

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "selected_test_engines": TARGET_ENGINES,
        "number_of_training_matches": NUMBER_OF_MATCHES,
        "matching_method": (
            "Nearest Euclidean distance using standardised means "
            "and standard deviations of operating settings over "
            "the same observed-cycle prefix."
        ),
        "matching_features": setting_columns,
        "sensor_features_used_for_matching": False,
        "rul_labels_used_for_matching": False,
        "limitations": [
            "Matching is based on operating-setting profiles only.",
            "Similar operating settings do not guarantee similar "
            "initial wear or degradation histories.",
            "Training engines are truncated to the test engine's "
            "observed prefix length for plotting.",
            "The same observed prefix length does not imply the "
            "same degradation stage.",
            "Sensor trajectory comparisons are descriptive."
        ],
        "matches": match_df.to_dict(orient="records"),
    }

    with open(
        OUTPUT_DIR / "trajectory_comparison_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nSAVED OUTPUTS")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {path.name}")

    print("\nComparable engine trajectory analysis completed successfully.")


if __name__ == "__main__":
    main()
