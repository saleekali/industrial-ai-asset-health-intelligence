
"""Automated tests for NASA C-MAPSS RUL feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.data.load_nasa import load_fd001
from src.features.rul_features import add_rul_features


@pytest.fixture(scope="module")
def sample_data():
    train, _, _ = load_fd001()
    return train.head(30).copy()


@pytest.fixture
def small_dataset():
    return pd.DataFrame(
        {
            "unit_number": [1, 1, 1, 2, 2, 2],
            "cycle": [1, 2, 3, 1, 2, 3],
            "sensor_1": [10, 20, 30, 100, 200, 300],
        }
    )


def test_feature_columns_are_created(small_dataset):
    result = add_rul_features(
        small_dataset,
        rolling_windows=(2,),
        lag_steps=(1,),
    )

    expected_columns = [
        "sensor_1_rolling_mean_2",
        "sensor_1_rolling_std_2",
        "sensor_1_lag_1",
    ]

    for column in expected_columns:
        assert column in result.columns


def test_rolling_mean_calculation(small_dataset):
    result = add_rul_features(
        small_dataset,
        rolling_windows=(2,),
        lag_steps=(1,),
    )

    expected = [10, 15, 25, 100, 150, 250]

    assert result["sensor_1_rolling_mean_2"].tolist() == expected


def test_rolling_std_calculation(small_dataset):
    result = add_rul_features(
        small_dataset,
        rolling_windows=(2,),
        lag_steps=(1,),
    )

    expected = [0, 5, 5, 0, 50, 50]

    np.testing.assert_allclose(
        result["sensor_1_rolling_std_2"],
        expected,
    )


def test_lag_features_use_previous_observations(small_dataset):
    result = add_rul_features(
        small_dataset,
        rolling_windows=(2,),
        lag_steps=(1, 2),
    )

    expected_lag_1 = [np.nan, 10, 20, np.nan, 100, 200]
    expected_lag_2 = [np.nan, np.nan, 10, np.nan, np.nan, 100]

    np.testing.assert_allclose(
        result["sensor_1_lag_1"],
        expected_lag_1,
        equal_nan=True,
    )

    np.testing.assert_allclose(
        result["sensor_1_lag_2"],
        expected_lag_2,
        equal_nan=True,
    )


def test_features_do_not_mix_engines(small_dataset):
    result = add_rul_features(
        small_dataset,
        rolling_windows=(2,),
        lag_steps=(1,),
    )

    engine_2_first_row = result[
        result["unit_number"] == 2
    ].iloc[0]

    assert engine_2_first_row["sensor_1_rolling_mean_2"] == 100
    assert pd.isna(engine_2_first_row["sensor_1_lag_1"])


def test_original_row_order_is_preserved():
    dataframe = pd.DataFrame(
        {
            "unit_number": [2, 1, 2, 1],
            "cycle": [1, 1, 2, 2],
            "sensor_1": [100, 10, 200, 20],
        },
        index=[8, 3, 9, 4],
    )

    result = add_rul_features(
        dataframe,
        rolling_windows=(2,),
        lag_steps=(1,),
    )

    assert result.index.tolist() == [8, 3, 9, 4]
    assert result["unit_number"].tolist() == [2, 1, 2, 1]
    assert result["cycle"].tolist() == [1, 1, 2, 2]


def test_original_dataframe_is_not_modified(small_dataset):
    original = small_dataset.copy(deep=True)

    add_rul_features(
        small_dataset,
        rolling_windows=(2,),
        lag_steps=(1,),
    )

    pd.testing.assert_frame_equal(small_dataset, original)


def test_default_features_work_on_fd001(sample_data):
    result = add_rul_features(sample_data)

    assert len(result) == len(sample_data)
    assert "sensor_1_rolling_mean_5" in result.columns
    assert "sensor_1_rolling_mean_10" in result.columns
    assert "sensor_1_lag_1" in result.columns
    assert "sensor_1_lag_2" in result.columns


def test_invalid_rolling_window_is_rejected(small_dataset):
    with pytest.raises(ValueError):
        add_rul_features(
            small_dataset,
            rolling_windows=(0,),
        )


def test_invalid_lag_is_rejected(small_dataset):
    with pytest.raises(ValueError):
        add_rul_features(
            small_dataset,
            lag_steps=(-1,),
        )


def test_missing_sensor_values_are_rejected(small_dataset):
    dataframe = small_dataset.copy()
    dataframe.loc[0, "sensor_1"] = np.nan

    with pytest.raises(ValueError):
        add_rul_features(dataframe)


def test_duplicate_engine_cycle_records_are_rejected(small_dataset):
    dataframe = pd.concat(
        [small_dataset, small_dataset.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        add_rul_features(dataframe)


def test_missing_required_column_is_rejected():
    dataframe = pd.DataFrame(
        {
            "unit_number": [1, 1],
            "sensor_1": [10, 20],
        }
    )

    with pytest.raises(ValueError):
        add_rul_features(dataframe)
