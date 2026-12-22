
"""Tests for the NASA C-MAPSS RUL dataset builder."""

import pandas as pd
import pytest

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets


@pytest.fixture(scope="module")
def original_fd001():
    """Load the original FD001 datasets once for the test module."""
    return load_fd001()


@pytest.fixture(scope="module")
def fd001_datasets(original_fd001):
    """Build the FD001 RUL datasets once for the test module."""
    train, test, rul = original_fd001

    return build_rul_datasets(
        train,
        test,
        rul,
    )


def test_training_dataset_has_expected_rows(fd001_datasets):
    training_dataset, _, _ = fd001_datasets

    assert len(training_dataset) == 20631


def test_test_dataset_has_one_row_per_engine(fd001_datasets):
    _, test_dataset, _ = fd001_datasets

    assert len(test_dataset) == 100
    assert test_dataset["unit_number"].nunique() == 100


def test_training_dataset_contains_rul_target(fd001_datasets):
    training_dataset, _, _ = fd001_datasets

    assert "rul" in training_dataset.columns


def test_test_dataset_contains_official_rul_target(fd001_datasets):
    _, test_dataset, _ = fd001_datasets

    assert "rul" in test_dataset.columns


def test_test_targets_match_official_rul(
    original_fd001,
    fd001_datasets,
):
    _, _, official_rul = original_fd001
    _, test_dataset, _ = fd001_datasets

    expected = (
        official_rul
        .set_index("unit_number")["true_rul"]
        .sort_index()
    )

    actual = (
        test_dataset
        .set_index("unit_number")["rul"]
        .sort_index()
    )

    pd.testing.assert_series_equal(
        actual,
        expected.rename("rul"),
        check_dtype=False,
    )


def test_feature_columns_exclude_identifiers_and_targets(
    fd001_datasets,
):
    training_dataset, test_dataset, feature_columns = fd001_datasets

    assert "unit_number" not in feature_columns
    assert "cycle" not in feature_columns
    assert "rul" not in feature_columns
    assert "true_rul" not in feature_columns

    assert set(feature_columns).issubset(training_dataset.columns)
    assert set(feature_columns).issubset(test_dataset.columns)


def test_training_and_test_feature_columns_match(fd001_datasets):
    training_dataset, test_dataset, feature_columns = fd001_datasets

    training_features = [
        column
        for column in training_dataset.columns
        if column not in {"unit_number", "cycle", "rul"}
    ]

    test_features = [
        column
        for column in test_dataset.columns
        if column not in {"unit_number", "cycle", "rul"}
    ]

    assert feature_columns == training_features
    assert feature_columns == test_features


def test_training_rul_is_non_negative(fd001_datasets):
    training_dataset, _, _ = fd001_datasets

    assert training_dataset["rul"].notna().all()
    assert (training_dataset["rul"] >= 0).all()


def test_test_dataset_contains_final_observed_cycles(
    original_fd001,
    fd001_datasets,
):
    _, original_test, _ = original_fd001
    _, test_dataset, _ = fd001_datasets

    expected_final_cycles = (
        original_test
        .groupby("unit_number")["cycle"]
        .max()
        .sort_index()
    )

    actual_final_cycles = (
        test_dataset
        .set_index("unit_number")["cycle"]
        .sort_index()
    )

    pd.testing.assert_series_equal(
        actual_final_cycles,
        expected_final_cycles,
        check_dtype=False,
        check_names=False,
    )


def test_overlapping_engine_numbers_are_allowed(fd001_datasets):
    training_dataset, test_dataset, _ = fd001_datasets

    # NASA C-MAPSS uses separate training and test populations.
    # Engine numbers are local to each file and may overlap.
    overlapping_ids = (
        set(training_dataset["unit_number"])
        .intersection(set(test_dataset["unit_number"]))
    )

    assert overlapping_ids == set(range(1, 101))


def test_training_and_test_feature_values_are_finite(
    fd001_datasets,
):
    training_dataset, test_dataset, feature_columns = fd001_datasets

    # Training may contain NaNs in early lag features.
    # Infinite values are never acceptable.
    assert not (
        training_dataset[feature_columns]
        .select_dtypes(include="number")
        .isin([float("inf"), float("-inf")])
        .any()
        .any()
    )

    # Final test observations must have complete engineered features.
    assert test_dataset[feature_columns].notna().all().all()


def test_training_lag_features_preserve_initial_missing_values(
    fd001_datasets,
):
    training_dataset, _, _ = fd001_datasets

    lag_columns = [
        column
        for column in training_dataset.columns
        if "_lag_" in column
    ]

    assert lag_columns

    # The first cycle of each engine has no previous observations.
    first_cycles = training_dataset[
        training_dataset["cycle"] == 1
    ]

    assert first_cycles[lag_columns].isna().all().all()


def test_input_data_is_not_modified(original_fd001):
    train, test, rul = original_fd001

    train_before = train.copy(deep=True)
    test_before = test.copy(deep=True)
    rul_before = rul.copy(deep=True)

    # The builder must complete successfully without mutating its inputs.
    build_rul_datasets(
        train,
        test,
        rul,
    )

    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(test, test_before)
    pd.testing.assert_frame_equal(rul, rul_before)


def test_empty_training_data_is_rejected(original_fd001):
    train, test, rul = original_fd001

    with pytest.raises(ValueError):
        build_rul_datasets(
            train.iloc[0:0].copy(),
            test,
            rul,
        )


def test_empty_test_data_is_rejected(original_fd001):
    train, test, rul = original_fd001

    with pytest.raises(ValueError):
        build_rul_datasets(
            train,
            test.iloc[0:0].copy(),
            rul,
        )


def test_missing_official_rul_engine_is_rejected(original_fd001):
    train, test, rul = original_fd001

    incomplete_rul = rul.iloc[:-1].copy()

    with pytest.raises(ValueError, match="RUL engine IDs"):
        build_rul_datasets(
            train,
            test,
            incomplete_rul,
        )


def test_duplicate_official_rul_engine_is_rejected(original_fd001):
    train, test, rul = original_fd001

    duplicated_rul = pd.concat(
        [rul, rul.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate engine IDs"):
        build_rul_datasets(
            train,
            test,
            duplicated_rul,
        )
