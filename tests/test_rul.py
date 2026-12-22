
"""Automated tests for NASA C-MAPSS RUL engineering."""

import pandas as pd
import pytest

from src.data.load_nasa import load_fd001
from src.preprocessing.rul import (
    add_training_rul,
    add_test_rul,
    add_capped_rul,
)


@pytest.fixture(scope="module")
def fd001_data():
    return load_fd001()


@pytest.fixture(scope="module")
def engineered_data(fd001_data):
    train, test, rul = fd001_data

    return (
        add_training_rul(train),
        add_test_rul(test, rul),
    )


def test_training_rul_starts_at_zero(engineered_data):
    train_rul, _ = engineered_data

    final_rows = train_rul.loc[
        train_rul.groupby("unit_number")["cycle"].idxmax()
    ]

    assert (final_rows["rul"] == 0).all()


def test_training_rul_is_non_negative(engineered_data):
    train_rul, _ = engineered_data

    assert (train_rul["rul"] >= 0).all()


def test_training_rul_calculation(fd001_data):
    train, _, _ = fd001_data
    result = add_training_rul(train)

    expected = (
        result.groupby("unit_number")["cycle"].transform("max")
        - result["cycle"]
    )

    pd.testing.assert_series_equal(
        result["rul"],
        expected.rename("rul"),
    )


def test_test_rul_matches_supplied_targets(fd001_data):
    _, test, rul = fd001_data
    result = add_test_rul(test, rul)

    final_rows = result.loc[
        result.groupby("unit_number")["cycle"].idxmax()
    ].sort_values("unit_number")

    expected = rul.sort_values("unit_number")["true_rul"].to_numpy()

    assert final_rows["rul"].tolist() == expected.tolist()


def test_test_rul_is_non_negative(engineered_data):
    _, test_rul = engineered_data

    assert (test_rul["rul"] >= 0).all()


def test_rul_cap_preserves_original_values(engineered_data):
    train_rul, _ = engineered_data
    result = add_capped_rul(train_rul, cap=125)

    assert result["rul"].equals(train_rul["rul"])
    assert (result["rul_capped"] <= 125).all()
    assert (
        result["rul_capped"]
        == result["rul"].clip(upper=125)
    ).all()


def test_rul_cap_rejects_zero():
    dataframe = pd.DataFrame({"rul": [10, 20]})

    with pytest.raises(ValueError):
        add_capped_rul(dataframe, cap=0)


def test_rul_cap_rejects_negative_values():
    dataframe = pd.DataFrame({"rul": [10, -2]})

    with pytest.raises(ValueError):
        add_capped_rul(dataframe, cap=125)


def test_training_rul_does_not_modify_original_data(fd001_data):
    train, _, _ = fd001_data
    original = train.copy(deep=True)

    add_training_rul(train)

    pd.testing.assert_frame_equal(train, original)


def test_test_rul_does_not_modify_original_data(fd001_data):
    _, test, rul = fd001_data
    original_test = test.copy(deep=True)
    original_rul = rul.copy(deep=True)

    add_test_rul(test, rul)

    pd.testing.assert_frame_equal(test, original_test)
    pd.testing.assert_frame_equal(rul, original_rul)
