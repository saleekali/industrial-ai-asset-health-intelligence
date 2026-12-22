
"""Feature engineering for NASA C-MAPSS RUL prediction.

Creates engine-specific rolling statistics and lag features.

All features use only the current and previous sensor observations.
No future observations from an engine are used.
"""

from __future__ import annotations

from numbers import Integral
from typing import Sequence

import numpy as np
import pandas as pd


def _validate_positive_integer_sequence(
    values: Sequence[int],
    name: str,
) -> tuple[int, ...]:
    """Validate a non-empty sequence of unique positive integers."""

    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of positive integers.")

    result = tuple(values)

    if not result:
        raise ValueError(f"{name} cannot be empty.")

    if any(
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value <= 0
        for value in result
    ):
        raise ValueError(
            f"Every value in {name} must be a positive integer."
        )

    if len(set(result)) != len(result):
        raise ValueError(f"{name} cannot contain duplicate values.")

    return result


def _validate_input(
    dataframe: pd.DataFrame,
    sensor_columns: Sequence[str] | None,
) -> list[str]:
    """Validate input data and identify sensor columns."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    if dataframe.columns.duplicated().any():
        raise ValueError("DataFrame contains duplicate column names.")

    required_columns = {"unit_number", "cycle"}
    missing_columns = required_columns.difference(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if sensor_columns is None:
        sensors = [
            column
            for column in dataframe.columns
            if column.startswith("sensor_")
        ]
    else:
        if isinstance(sensor_columns, (str, bytes)):
            raise TypeError(
                "sensor_columns must be a sequence of column names."
            )

        if not isinstance(sensor_columns, Sequence):
            raise TypeError(
                "sensor_columns must be a sequence of column names."
            )

        sensors = list(sensor_columns)

    if not sensors:
        raise ValueError("No sensor columns were identified.")

    if any(not isinstance(column, str) for column in sensors):
        raise TypeError("All sensor column names must be strings.")

    if len(set(sensors)) != len(sensors):
        raise ValueError("sensor_columns cannot contain duplicates.")

    missing_sensors = set(sensors).difference(dataframe.columns)

    if missing_sensors:
        raise ValueError(
            f"Sensor columns not found: {sorted(missing_sensors)}"
        )

    reserved_columns = {
        "unit_number",
        "cycle",
        "rul",
        "true_rul",
    }

    if reserved_columns.intersection(sensors):
        raise ValueError(
            "Engine identifiers, cycle numbers, and RUL targets "
            "cannot be used as sensor columns."
        )

    for column in ["unit_number", "cycle", *sensors]:
        if not pd.api.types.is_numeric_dtype(dataframe[column]):
            raise TypeError(f"Column '{column}' must be numeric.")

        values = dataframe[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Column '{column}' contains missing or non-finite values."
            )

    if (dataframe["unit_number"] <= 0).any():
        raise ValueError("Engine numbers must be positive.")

    if (dataframe["cycle"] <= 0).any():
        raise ValueError("Cycle numbers must be positive.")

    if not np.equal(
        dataframe["unit_number"],
        np.floor(dataframe["unit_number"]),
    ).all():
        raise ValueError("Engine numbers must be integers.")

    if not np.equal(
        dataframe["cycle"],
        np.floor(dataframe["cycle"]),
    ).all():
        raise ValueError("Cycle numbers must be integers.")

    if dataframe.duplicated(["unit_number", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records detected.")

    return sensors


def add_rul_features(
    dataframe: pd.DataFrame,
    sensor_columns: Sequence[str] | None = None,
    rolling_windows: Sequence[int] = (5, 10),
    lag_steps: Sequence[int] = (1, 2),
) -> pd.DataFrame:
    """Create rolling and lag features for RUL prediction.

    Rolling statistics:
        - Rolling mean
        - Rolling population standard deviation (ddof=0)

    Lag features:
        - Previous sensor observations at specified lag distances.

    Rolling windows include the current observation and previous
    observations. Lag features use previous observations only.

    Calculations are performed independently for each engine.

    Original row order, index, and data are preserved.
    The input DataFrame is never modified.
    """

    windows = _validate_positive_integer_sequence(
        rolling_windows,
        "rolling_windows",
    )

    lags = _validate_positive_integer_sequence(
        lag_steps,
        "lag_steps",
    )

    sensors = _validate_input(dataframe, sensor_columns)

    generated_names = []

    for sensor in sensors:
        for window in windows:
            generated_names.extend(
                [
                    f"{sensor}_rolling_mean_{window}",
                    f"{sensor}_rolling_std_{window}",
                ]
            )

        for lag in lags:
            generated_names.append(f"{sensor}_lag_{lag}")

    collisions = set(dataframe.columns).intersection(generated_names)

    if collisions:
        raise ValueError(
            "Generated feature names already exist in the input: "
            f"{sorted(collisions)}"
        )

    # Reset the working index to avoid alignment problems when the
    # original DataFrame contains duplicate index labels.
    original_index = dataframe.index.copy()

    working = dataframe.copy(deep=True).reset_index(drop=True)

    # Sort chronologically within each engine.
    working["__original_order"] = np.arange(len(working))

    working = working.sort_values(
        ["unit_number", "cycle"],
        kind="stable",
    ).reset_index(drop=True)

    grouped = working.groupby(
        "unit_number",
        sort=False,
    )

    # Collect features separately to avoid repeated DataFrame insertion.
    feature_data = {}

    for sensor in sensors:
        sensor_group = grouped[sensor]

        for window in windows:
            feature_data[
                f"{sensor}_rolling_mean_{window}"
            ] = sensor_group.transform(
                lambda series: series.rolling(
                    window=window,
                    min_periods=1,
                ).mean()
            ).to_numpy()

            feature_data[
                f"{sensor}_rolling_std_{window}"
            ] = sensor_group.transform(
                lambda series: series.rolling(
                    window=window,
                    min_periods=1,
                ).std(ddof=0)
            ).to_numpy()

        for lag in lags:
            feature_data[f"{sensor}_lag_{lag}"] = (
                sensor_group.shift(lag).to_numpy()
            )

    engineered = pd.DataFrame(feature_data)

    # Join all engineered columns in one operation.
    result = pd.concat(
        [working, engineered],
        axis=1,
    )

    # Restore original row order.
    result = result.sort_values(
        "__original_order",
        kind="stable",
    )

    result = result.drop(columns="__original_order")

    # Restore the original index, including duplicate labels.
    result.index = original_index

    return result
