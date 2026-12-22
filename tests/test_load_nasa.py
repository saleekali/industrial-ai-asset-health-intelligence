
"""Automated tests for the NASA C-MAPSS FD001 data loader."""

import pandas as pd
import pytest

from src.data.load_nasa import FD001_COLUMNS, load_fd001


@pytest.fixture(scope="module")
def fd001_data():
    """Load FD001 data once for the test module."""
    return load_fd001()


def test_training_data_shape(fd001_data):
    train_df, _, _ = fd001_data

    assert train_df.shape == (20631, 26)


def test_test_data_shape(fd001_data):
    _, test_df, _ = fd001_data

    assert test_df.shape == (13096, 26)


def test_rul_data_shape(fd001_data):
    _, _, rul_df = fd001_data

    assert rul_df.shape == (100, 2)


def test_column_names(fd001_data):
    train_df, test_df, _ = fd001_data

    assert train_df.columns.tolist() == FD001_COLUMNS
    assert test_df.columns.tolist() == FD001_COLUMNS


def test_engine_counts(fd001_data):
    train_df, test_df, _ = fd001_data

    assert train_df["unit_number"].nunique() == 100
    assert test_df["unit_number"].nunique() == 100


def test_rul_engine_alignment(fd001_data):
    _, test_df, rul_df = fd001_data

    expected_units = sorted(test_df["unit_number"].unique())

    assert rul_df["unit_number"].tolist() == expected_units
    assert rul_df["unit_number"].is_unique


def test_rul_values_are_valid(fd001_data):
    _, _, rul_df = fd001_data

    assert rul_df["true_rul"].notna().all()
    assert (rul_df["true_rul"] >= 0).all()


def test_training_and_test_data_are_valid(fd001_data):
    train_df, test_df, _ = fd001_data

    for dataframe in (train_df, test_df):
        assert dataframe.notna().all().all()
        assert dataframe.select_dtypes(include="number").apply(
            lambda column: column.map(pd.notna).all()
        ).all()


def test_cycles_start_at_one(fd001_data):
    train_df, test_df, _ = fd001_data

    for dataframe in (train_df, test_df):
        first_cycles = dataframe.groupby("unit_number")["cycle"].min()

        assert (first_cycles == 1).all()


def test_cycles_increase_within_engines(fd001_data):
    train_df, test_df, _ = fd001_data

    for dataframe in (train_df, test_df):
        differences = (
            dataframe.groupby("unit_number")["cycle"].diff().dropna()
        )

        assert (differences > 0).all()
