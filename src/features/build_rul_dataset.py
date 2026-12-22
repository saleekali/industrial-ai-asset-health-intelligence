
"""Build leakage-aware NASA C-MAPSS datasets for RUL modelling."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.features.rul_features import add_rul_features
from src.preprocessing.rul import add_training_rul, add_test_rul


IDENTIFIER_COLUMNS = {"unit_number", "cycle"}
TARGET_COLUMN = "rul"


def _validate_dataframe(
    dataframe: pd.DataFrame,
    name: str,
    required_columns: set[str],
) -> None:
    """Validate DataFrame structure and available identifier columns."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError(f"{name} cannot be empty.")

    if dataframe.columns.duplicated().any():
        raise ValueError(f"{name} contains duplicate column names.")

    missing = required_columns.difference(dataframe.columns)
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing)}"
        )

    # Validate identifiers only when they exist in this particular file.
    # The official RUL file has unit_number but does not have cycle.
    for column in ("unit_number", "cycle"):
        if column not in dataframe.columns:
            continue

        values = pd.to_numeric(dataframe[column], errors="coerce")

        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(
                f"{name}.{column} must contain finite numeric values."
            )

        if (values <= 0).any():
            raise ValueError(
                f"{name}.{column} must contain positive values."
            )

        if not np.equal(values, np.floor(values)).all():
            raise ValueError(
                f"{name}.{column} must contain integer values."
            )


def _validate_engine_cycles(
    dataframe: pd.DataFrame,
    name: str,
) -> None:
    """Check that engine-cycle records are unique and increasing."""

    if dataframe.duplicated(["unit_number", "cycle"]).any():
        raise ValueError(
            f"{name} contains duplicate engine-cycle records."
        )

    ordered = dataframe.sort_values(
        ["unit_number", "cycle"]
    )

    differences = ordered.groupby("unit_number")["cycle"].diff()

    if (differences.dropna() <= 0).any():
        raise ValueError(
            f"{name} contains non-increasing engine cycles."
        )


def _validate_rul_targets(rul_df: pd.DataFrame) -> None:
    """Validate official RUL targets and their engine identifiers."""

    if rul_df["unit_number"].duplicated().any():
        raise ValueError(
            "Official RUL data contains duplicate engine IDs."
        )

    targets = pd.to_numeric(
        rul_df["true_rul"],
        errors="coerce",
    )

    if targets.isna().any() or not np.isfinite(targets).all():
        raise ValueError(
            "Official RUL targets must be finite numeric values."
        )

    if (targets < 0).any():
        raise ValueError(
            "Official RUL targets cannot be negative."
        )

    if not np.equal(targets, np.floor(targets)).all():
        raise ValueError(
            "Official RUL targets must be integer values."
        )


def build_rul_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    rolling_windows: Sequence[int] = (5, 10),
    lag_steps: Sequence[int] = (1, 2),
    sensor_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build training and official test datasets for RUL modelling.

    Training:
        Uses every training cycle and derives RUL from each engine's
        run-to-failure trajectory.

    Testing:
        Engineers features across each complete observed test trajectory,
        then retains the final observed cycle for each engine. Its target
        is taken from the official test RUL file.

    Training and test engine numbers may overlap. Engine identifiers
    are local to their respective C-MAPSS files.

    Initial lag-feature NaNs in training data are intentionally preserved.
    Missing-value handling must be fitted later using training data only.
    """

    # Validate the training and test trajectory files.
    _validate_dataframe(
        train_df,
        "train_df",
        {"unit_number", "cycle"},
    )

    _validate_dataframe(
        test_df,
        "test_df",
        {"unit_number", "cycle"},
    )

    # The official RUL file has no cycle column.
    _validate_dataframe(
        rul_df,
        "rul_df",
        {"unit_number", "true_rul"},
    )

    _validate_engine_cycles(train_df, "Training data")
    _validate_engine_cycles(test_df, "Test data")
    _validate_rul_targets(rul_df)

    # Check that the training and test sensor schemas match.
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError(
            "Training and test data must have identical columns "
            "in the same order."
        )

    train_engines = set(train_df["unit_number"].unique())
    test_engines = set(test_df["unit_number"].unique())
    rul_engines = set(rul_df["unit_number"].unique())

    if not train_engines:
        raise ValueError(
            "Training data must contain at least one engine."
        )

    # Official test targets must match the test engine IDs exactly.
    if test_engines != rul_engines:
        missing_targets = sorted(test_engines - rul_engines)
        unexpected_targets = sorted(rul_engines - test_engines)

        raise ValueError(
            "Official RUL engine IDs do not match test engine IDs. "
            f"Missing targets: {missing_targets}; "
            f"unexpected targets: {unexpected_targets}."
        )

    # Derive RUL for every training cycle.
    training_with_rul = add_training_rul(
        train_df.copy(),
        target_column=TARGET_COLUMN,
    )

    # Derive per-cycle RUL for the observed test trajectories.
    test_with_rul = add_test_rul(
        test_df.copy(),
        rul_df.copy(),
        target_column=TARGET_COLUMN,
    )

    # Engineer features independently within each engine.
    training_featured = add_rul_features(
        training_with_rul,
        sensor_columns=sensor_columns,
        rolling_windows=rolling_windows,
        lag_steps=lag_steps,
    )

    test_featured = add_rul_features(
        test_with_rul,
        sensor_columns=sensor_columns,
        rolling_windows=rolling_windows,
        lag_steps=lag_steps,
    )

    # Retain the final observed cycle for every test engine.
    final_indices = (
        test_featured
        .groupby("unit_number")["cycle"]
        .idxmax()
    )

    test_dataset = (
        test_featured
        .loc[final_indices]
        .sort_values("unit_number")
        .reset_index(drop=True)
    )

    training_dataset = (
        training_featured
        .sort_values(["unit_number", "cycle"])
        .reset_index(drop=True)
    )

    # Exclude identifiers and target from model input features.
    excluded_columns = IDENTIFIER_COLUMNS | {TARGET_COLUMN}

    feature_columns = [
        column
        for column in training_dataset.columns
        if column not in excluded_columns
    ]

    test_feature_columns = [
        column
        for column in test_dataset.columns
        if column not in excluded_columns
    ]

    if not feature_columns:
        raise ValueError(
            "No model input features were generated."
        )

    if feature_columns != test_feature_columns:
        raise ValueError(
            "Training and test feature columns do not match."
        )

    # Final test observations must have complete engineered features.
    if test_dataset[feature_columns].isna().any().any():
        raise ValueError(
            "Final test observations contain missing engineered features."
        )

    test_feature_values = test_dataset[
        feature_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(test_feature_values).all():
        raise ValueError(
            "Final test observations contain non-finite features."
        )

    # Training lag features may legitimately be NaN at the beginning
    # of each engine trajectory. Preserve those rows.
    if training_dataset[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Training RUL targets contain missing values."
        )

    if not np.isfinite(
        training_dataset[TARGET_COLUMN].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Training RUL targets contain non-finite values."
        )

    if (training_dataset[TARGET_COLUMN] < 0).any():
        raise ValueError(
            "Training RUL targets cannot be negative."
        )

    # Confirm final test targets match the official RUL values.
    expected_targets = (
        rul_df
        .set_index("unit_number")["true_rul"]
        .sort_index()
        .to_numpy(dtype=float)
    )

    actual_targets = (
        test_dataset
        .set_index("unit_number")[TARGET_COLUMN]
        .sort_index()
        .to_numpy(dtype=float)
    )

    if not np.array_equal(actual_targets, expected_targets):
        raise ValueError(
            "Final test RUL targets do not match the official RUL file."
        )

    return training_dataset, test_dataset, feature_columns
