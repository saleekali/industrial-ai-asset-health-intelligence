
"""NASA C-MAPSS FD001 data loading and validation.

This module loads the original FD001 training, test, and RUL files.
It does not modify or overwrite any raw dataset files.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Resolve the project root from this file's location:
# Industrial-AI-Asset-Health-Intelligence/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "nasa_cmapps"

FD001_COLUMNS = (
    ["unit_number", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

EXPECTED_COLUMN_COUNT = 26


def _validate_numeric_data(
    dataframe: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Validate numeric values and reject missing or infinite data."""

    if dataframe.empty:
        raise ValueError(f"{dataset_name} dataset is empty.")

    if dataframe.isnull().any().any():
        raise ValueError(
            f"{dataset_name} dataset contains missing values."
        )

    numeric_values = dataframe.to_numpy(dtype=np.float64)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            f"{dataset_name} dataset contains infinite or "
            "non-finite values."
        )


def _validate_engine_cycles(
    dataframe: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Check engine identifiers and cycle ordering."""

    if (dataframe["unit_number"] <= 0).any():
        raise ValueError(
            f"{dataset_name} contains invalid engine identifiers."
        )

    if (dataframe["cycle"] <= 0).any():
        raise ValueError(
            f"{dataset_name} contains invalid cycle numbers."
        )

    if dataframe.duplicated(
        subset=["unit_number", "cycle"]
    ).any():
        raise ValueError(
            f"{dataset_name} contains duplicate engine-cycle records."
        )

    cycle_differences = (
        dataframe.groupby("unit_number", sort=False)["cycle"].diff()
    )

    if (cycle_differences.dropna() <= 0).any():
        raise ValueError(
            f"{dataset_name} contains non-increasing engine cycles."
        )


def load_fd001(
    data_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate NASA C-MAPSS FD001 datasets.

    Parameters
    ----------
    data_dir:
        Directory containing train_FD001.txt, test_FD001.txt,
        and RUL_FD001.txt. If omitted, the project's default
        data/raw/nasa_cmapps directory is used.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        train_df:
            Training trajectories with named columns.

        test_df:
            Test trajectories with named columns.

        rul_df:
            Test RUL targets with unit_number and true_rul columns.

    Raises
    ------
    FileNotFoundError:
        If one or more required files are missing.

    ValueError:
        If the dataset structure or validation checks fail.
    """

    folder = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    required_files = {
        "train": folder / "train_FD001.txt",
        "test": folder / "test_FD001.txt",
        "rul": folder / "RUL_FD001.txt",
    }

    # Check all required files before attempting to load them.
    missing_files = [
        str(file_path)
        for file_path in required_files.values()
        if not file_path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required NASA FD001 files were not found:\n"
            + "\n".join(missing_files)
        )

    # Load original whitespace-delimited files.
    train_df = pd.read_csv(
        required_files["train"],
        sep=r"\s+",
        header=None,
    )

    test_df = pd.read_csv(
        required_files["test"],
        sep=r"\s+",
        header=None,
    )

    rul_raw = pd.read_csv(
        required_files["rul"],
        sep=r"\s+",
        header=None,
    )

    # Validate the original file structures.
    if train_df.shape[1] != EXPECTED_COLUMN_COUNT:
        raise ValueError(
            f"Training data must contain {EXPECTED_COLUMN_COUNT} "
            f"columns; found {train_df.shape[1]}."
        )

    if test_df.shape[1] != EXPECTED_COLUMN_COUNT:
        raise ValueError(
            f"Test data must contain {EXPECTED_COLUMN_COUNT} "
            f"columns; found {test_df.shape[1]}."
        )

    if rul_raw.shape[1] != 1:
        raise ValueError(
            "The FD001 RUL file must contain exactly one column."
        )

    # Assign meaningful column names.
    train_df.columns = FD001_COLUMNS
    test_df.columns = FD001_COLUMNS

    # Validate numerical data.
    _validate_numeric_data(train_df, "Training")
    _validate_numeric_data(test_df, "Test")
    _validate_numeric_data(rul_raw, "RUL")

    # Validate engine identifiers and cycle sequences.
    _validate_engine_cycles(train_df, "Training")
    _validate_engine_cycles(test_df, "Test")

    # Verify that training and test engine identifiers are unique.
    train_units = train_df["unit_number"].unique()
    test_units = test_df["unit_number"].unique()

    if len(train_units) != len(set(train_units)):
        raise ValueError("Duplicate training engine identifiers found.")

    if len(test_units) != len(set(test_units)):
        raise ValueError("Duplicate test engine identifiers found.")

    # RUL values correspond to test engines in ascending unit order.
    test_unit_numbers = np.sort(test_units)

    if len(rul_raw) != len(test_unit_numbers):
        raise ValueError(
            "RUL target count does not match the number of "
            f"test engines: {len(rul_raw)} targets for "
            f"{len(test_unit_numbers)} engines."
        )

    rul_df = pd.DataFrame(
        {
            "unit_number": test_unit_numbers,
            "true_rul": rul_raw.iloc[:, 0].to_numpy(),
        }
    )

    print("NASA C-MAPSS FD001 loaded and validated successfully.")
    print(f"Training shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(f"RUL shape: {rul_df.shape}")
    print(f"Training engines: {train_df['unit_number'].nunique()}")
    print(f"Test engines: {test_df['unit_number'].nunique()}")

    return train_df, test_df, rul_df
