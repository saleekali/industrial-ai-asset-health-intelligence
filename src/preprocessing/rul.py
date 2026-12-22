
"""RUL target engineering for NASA C-MAPSS datasets.

Supports:
- Training RUL calculation from run-to-failure trajectories.
- Test RUL reconstruction using the supplied final-cycle targets.
- Optional capped RUL targets without overwriting original targets.

All functions return copies and leave their input DataFrames unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_ENGINE_COLUMNS = {"unit_number", "cycle"}


def _validate_engine_data(dataframe: pd.DataFrame, name: str) -> None:
    """Validate the minimum structure required for RUL engineering."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    missing_columns = REQUIRED_ENGINE_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if dataframe.empty:
        raise ValueError(f"{name} cannot be empty.")

    if dataframe[list(REQUIRED_ENGINE_COLUMNS)].isnull().any().any():
        raise ValueError(
            f"{name} contains missing engine identifiers or cycles."
        )

    if not np.isfinite(
        dataframe[["unit_number", "cycle"]].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            f"{name} contains non-finite engine identifiers or cycles."
        )

    if (dataframe["unit_number"] <= 0).any():
        raise ValueError(f"{name} contains invalid engine identifiers.")

    if (dataframe["cycle"] <= 0).any():
        raise ValueError(f"{name} contains invalid cycle numbers.")

    if dataframe.duplicated(
        subset=["unit_number", "cycle"]
    ).any():
        raise ValueError(
            f"{name} contains duplicate engine-cycle records."
        )

    differences = (
        dataframe.groupby("unit_number")["cycle"].diff().dropna()
    )

    if (differences <= 0).any():
        raise ValueError(
            f"{name} contains non-increasing engine cycles."
        )


def add_training_rul(
    train_df: pd.DataFrame,
    target_column: str = "rul",
) -> pd.DataFrame:
    """Calculate RUL for complete training engine trajectories.

    RUL = maximum observed cycle for an engine - current cycle.

    The final observed cycle of each training engine receives RUL = 0.

    Parameters
    ----------
    train_df:
        Training trajectories containing unit_number and cycle.

    target_column:
        Name of the generated RUL target column.

    Returns
    -------
    pd.DataFrame
        Copy of the training data with an additional RUL column.
    """

    _validate_engine_data(train_df, "Training data")

    if not target_column or target_column in train_df.columns:
        raise ValueError(
            "Target column name must be non-empty and must not "
            "already exist in the training data."
        )

    result = train_df.copy()

    maximum_cycles = result.groupby("unit_number")["cycle"].transform(
        "max"
    )

    result[target_column] = maximum_cycles - result["cycle"]

    return result


def add_test_rul(
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    target_column: str = "rul",
) -> pd.DataFrame:
    """Reconstruct per-cycle RUL for test engine trajectories.

    The supplied RUL value represents the remaining cycles after the
    final observed cycle of each test engine.

    For an earlier observed cycle:

        RUL = supplied final-cycle RUL
              + (final observed cycle - current cycle)

    Parameters
    ----------
    test_df:
        Test trajectories containing unit_number and cycle.

    rul_df:
        Test RUL targets containing unit_number and true_rul.

    target_column:
        Name of the generated per-cycle RUL column.

    Returns
    -------
    pd.DataFrame
        Copy of test data with reconstructed RUL targets.
    """

    _validate_engine_data(test_df, "Test data")

    if not isinstance(rul_df, pd.DataFrame):
        raise TypeError("RUL targets must be a pandas DataFrame.")

    required_rul_columns = {"unit_number", "true_rul"}
    missing_columns = required_rul_columns - set(rul_df.columns)

    if missing_columns:
        raise ValueError(
            "RUL targets are missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if rul_df.empty:
        raise ValueError("RUL targets cannot be empty.")

    if rul_df[list(required_rul_columns)].isnull().any().any():
        raise ValueError("RUL targets contain missing values.")

    if not np.isfinite(
        rul_df[["unit_number", "true_rul"]].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("RUL targets contain non-finite values.")

    if (rul_df["unit_number"] <= 0).any():
        raise ValueError("RUL targets contain invalid engine identifiers.")

    if (rul_df["true_rul"] < 0).any():
        raise ValueError("RUL targets cannot be negative.")

    if rul_df["unit_number"].duplicated().any():
        raise ValueError("RUL targets contain duplicate engine identifiers.")

    if not target_column or target_column in test_df.columns:
        raise ValueError(
            "Target column name must be non-empty and must not "
            "already exist in the test data."
        )

    test_units = set(test_df["unit_number"].unique())
    rul_units = set(rul_df["unit_number"].unique())

    if test_units != rul_units:
        raise ValueError(
            "Test engine identifiers do not match RUL target "
            "engine identifiers. "
            f"Missing targets: {sorted(test_units - rul_units)}. "
            f"Unexpected targets: {sorted(rul_units - test_units)}."
        )

    result = test_df.copy()

    final_cycles = (
        result.groupby("unit_number")["cycle"]
        .max()
        .rename("final_cycle")
        .reset_index()
    )

    targets = rul_df[["unit_number", "true_rul"]].copy()

    result = result.merge(
        final_cycles,
        on="unit_number",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    result = result.merge(
        targets,
        on="unit_number",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    result[target_column] = (
        result["true_rul"]
        + result["final_cycle"]
        - result["cycle"]
    )

    result = result.drop(columns=["final_cycle", "true_rul"])

    return result


def add_capped_rul(
    dataframe: pd.DataFrame,
    cap: int,
    source_column: str = "rul",
    target_column: str = "rul_capped",
) -> pd.DataFrame:
    """Create an optional capped RUL target.

    The original RUL column is preserved.

    Capped RUL = min(original RUL, cap).

    Parameters
    ----------
    dataframe:
        DataFrame containing an existing RUL target.

    cap:
        Positive integer maximum RUL value.

    source_column:
        Existing RUL column to cap.

    target_column:
        Name of the new capped RUL column.

    Returns
    -------
    pd.DataFrame
        Copy containing both original and capped RUL targets.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if source_column not in dataframe.columns:
        raise ValueError(
            f"Source target column '{source_column}' was not found."
        )

    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)):
        raise TypeError("RUL cap must be a positive integer.")

    if cap <= 0:
        raise ValueError("RUL cap must be greater than zero.")

    if not target_column or target_column in dataframe.columns:
        raise ValueError(
            "Target column name must be non-empty and must not "
            "already exist in the input data."
        )

    values = dataframe[source_column]

    if values.isnull().any():
        raise ValueError("Source RUL target contains missing values.")

    if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
        raise ValueError("Source RUL target contains non-finite values.")

    if (values < 0).any():
        raise ValueError("Source RUL values cannot be negative.")

    result = dataframe.copy()
    result[target_column] = result[source_column].clip(upper=cap)

    return result
