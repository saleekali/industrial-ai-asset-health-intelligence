
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.data.load_nasa import load_fd001
from src.features.build_rul_dataset import build_rul_datasets


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
SEQUENCE_LENGTH = 30
FIXED_CYCLE = 100

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------
# LOAD AND SPLIT DATA BY ENGINE
# ---------------------------------------------------------

def load_engine_split():

    print("\nLoading NASA C-MAPSS FD001...")

    train_df, test_df, rul_df = load_fd001()

    training_dataset, _, _ = build_rul_datasets(
        train_df,
        test_df,
        rul_df,
    )

    groups = training_dataset["unit_number"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    train_indices, validation_indices = next(
        splitter.split(
            training_dataset,
            groups=groups,
        )
    )

    train_data = training_dataset.iloc[
        train_indices
    ].copy()

    validation_data = training_dataset.iloc[
        validation_indices
    ].copy()

    train_engine_ids = sorted(
        train_data["unit_number"].unique().tolist()
    )

    validation_engine_ids = sorted(
        validation_data["unit_number"].unique().tolist()
    )

    # Prevent engine leakage.
    if set(train_engine_ids).intersection(validation_engine_ids):
        raise ValueError(
            "Engine leakage detected between training and validation."
        )

    print(f"Training engines: {len(train_engine_ids)}")
    print(f"Validation engines: {len(validation_engine_ids)}")

    return (
        train_data,
        validation_data,
        train_engine_ids,
        validation_engine_ids,
    )


# ---------------------------------------------------------
# SELECT ORIGINAL SENSOR FEATURES
# ---------------------------------------------------------

def select_sensor_features(train_data):

    # Original NASA C-MAPSS columns only.
    # Do not include engineered rolling or lag features.

    candidate_features = [
        f"setting_{i}" for i in range(1, 4)
    ] + [
        f"sensor_{i}" for i in range(1, 22)
    ]

    missing_features = [
        column
        for column in candidate_features
        if column not in train_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing original sensor features: {missing_features}"
        )

    # Remove constant features based only on training data.
    feature_variances = train_data[
        candidate_features
    ].var()

    selected_features = feature_variances[
        feature_variances > 0
    ].index.tolist()

    if not selected_features:
        raise ValueError(
            "No non-constant sensor features found."
        )

    if train_data[selected_features].isna().any().any():
        raise ValueError(
            "Original training sensor measurements contain missing values."
        )

    return selected_features


# ---------------------------------------------------------
# SCALE FEATURES WITHOUT VALIDATION LEAKAGE
# ---------------------------------------------------------

def scale_engine_data(
    train_data,
    validation_data,
    feature_columns,
):

    scaler = StandardScaler()

    # Fit the scaler using training engines only.
    scaler.fit(
        train_data[feature_columns]
    )

    train_scaled = train_data.copy()
    validation_scaled = validation_data.copy()

    train_scaled[feature_columns] = scaler.transform(
        train_data[feature_columns]
    )

    validation_scaled[feature_columns] = scaler.transform(
        validation_data[feature_columns]
    )

    return train_scaled, validation_scaled, scaler


# ---------------------------------------------------------
# GENERATE SEQUENCES ENGINE BY ENGINE
# ---------------------------------------------------------

def create_engine_sequences(
    dataframe,
    feature_columns,
    sequence_length=SEQUENCE_LENGTH,
):

    if (
        not isinstance(sequence_length, int)
        or isinstance(sequence_length, bool)
        or sequence_length <= 0
    ):
        raise ValueError(
            "sequence_length must be a positive integer."
        )

    required_columns = [
        "unit_number",
        "cycle",
        "rul",
    ]

    missing = [
        column
        for column in required_columns + feature_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if dataframe.empty:
        raise ValueError(
            "Cannot generate sequences from an empty dataset."
        )

    if dataframe[
        required_columns + feature_columns
    ].isna().any().any():
        raise ValueError(
            "Sequence input contains missing values."
        )

    if not np.isfinite(
        dataframe[feature_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Sequence input contains non-finite feature values."
        )

    sequences = []
    targets = []
    metadata = []

    # Generate sequences independently for each engine.
    for engine_id, engine_data in dataframe.groupby(
        "unit_number",
        sort=True,
    ):

        engine_data = engine_data.sort_values(
            "cycle"
        )

        if engine_data["cycle"].duplicated().any():
            raise ValueError(
                f"Duplicate cycles found for engine {engine_id}."
            )

        cycles = engine_data[
            "cycle"
        ].to_numpy(dtype=np.int32)

        # Ensure cycles are consecutive.
        if len(cycles) > 1 and not np.all(
            np.diff(cycles) == 1
        ):
            raise ValueError(
                f"Non-consecutive cycles found for engine {engine_id}."
            )

        feature_values = engine_data[
            feature_columns
        ].to_numpy(dtype=np.float32)

        rul_values = engine_data[
            "rul"
        ].to_numpy(dtype=np.float32)

        if len(engine_data) < sequence_length:
            continue

        for end_index in range(
            sequence_length - 1,
            len(engine_data),
        ):

            start_index = (
                end_index - sequence_length + 1
            )

            sequence = feature_values[
                start_index:end_index + 1
            ]

            target = rul_values[end_index]

            sequences.append(sequence)
            targets.append(target)

            metadata.append({
                "unit_number": int(engine_id),
                "cycle": int(cycles[end_index]),
                "actual_rul": float(target),
            })

    if not sequences:
        raise ValueError(
            "No sequences generated. Check sequence length and data."
        )

    X = np.stack(
        sequences
    ).astype(np.float32)

    y = np.asarray(
        targets,
        dtype=np.float32,
    )

    metadata_df = pd.DataFrame(metadata)

    return X, y, metadata_df


# ---------------------------------------------------------
# BUILD COMPLETE LSTM DATASET
# ---------------------------------------------------------

def build_lstm_datasets(
    sequence_length=SEQUENCE_LENGTH,
):

    (
        train_data,
        validation_data,
        train_engine_ids,
        validation_engine_ids,
    ) = load_engine_split()

    print("\nSelecting original sensor measurements...")

    feature_columns = select_sensor_features(
        train_data
    )

    print(f"Selected features: {len(feature_columns)}")
    print(feature_columns)

    print("\nScaling sensor measurements...")

    (
        train_scaled,
        validation_scaled,
        scaler,
    ) = scale_engine_data(
        train_data,
        validation_data,
        feature_columns,
    )

    print("\nGenerating training sequences...")

    X_train, y_train, train_metadata = create_engine_sequences(
        train_scaled,
        feature_columns,
        sequence_length,
    )

    print("\nGenerating validation sequences...")

    (
        X_validation,
        y_validation,
        validation_metadata,
    ) = create_engine_sequences(
        validation_scaled,
        feature_columns,
        sequence_length,
    )

    # Verify that every validation engine has a cycle-100 sequence.
    fixed_cycle_data = validation_metadata[
        validation_metadata["cycle"] == FIXED_CYCLE
    ]

    fixed_cycle_engines = fixed_cycle_data[
        "unit_number"
    ].nunique()

    if fixed_cycle_engines != len(validation_engine_ids):
        raise ValueError(
            "Not every validation engine has a cycle-100 sequence. "
            f"Expected {len(validation_engine_ids)}, "
            f"found {fixed_cycle_engines}."
        )

    # Verify engine separation in generated sequences.
    train_sequence_engines = set(
        train_metadata["unit_number"].unique()
    )

    validation_sequence_engines = set(
        validation_metadata["unit_number"].unique()
    )

    if train_sequence_engines.intersection(
        validation_sequence_engines
    ):
        raise ValueError(
            "Engine leakage detected in generated sequences."
        )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_validation": X_validation,
        "y_validation": y_validation,
        "train_metadata": train_metadata,
        "validation_metadata": validation_metadata,
        "feature_columns": feature_columns,
        "train_engine_ids": train_engine_ids,
        "validation_engine_ids": validation_engine_ids,
        "scaler": scaler,
        "sequence_length": sequence_length,
    }


# ---------------------------------------------------------
# MAIN - VERIFY SEQUENCE PREPARATION
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("LSTM - NASA C-MAPSS FD001 SEQUENCE PREPARATION")
    print("=" * 65)

    data = build_lstm_datasets(
        sequence_length=SEQUENCE_LENGTH
    )

    print("\nENGINE SPLIT")
    print(
        f"Training engines: "
        f"{len(data['train_engine_ids'])}"
    )
    print(
        f"Validation engines: "
        f"{len(data['validation_engine_ids'])}"
    )

    print("\nFEATURE INFORMATION")
    print(
        f"Selected original sensor features: "
        f"{len(data['feature_columns'])}"
    )

    print(data["feature_columns"])

    print("\nSEQUENCE INFORMATION")
    print(
        f"Sequence length: "
        f"{data['sequence_length']}"
    )
    print(
        f"Training sequences: "
        f"{len(data['X_train'])}"
    )
    print(
        f"Validation sequences: "
        f"{len(data['X_validation'])}"
    )

    print("\nARRAY SHAPES")
    print(
        f"X_train: "
        f"{data['X_train'].shape}"
    )
    print(
        f"y_train: "
        f"{data['y_train'].shape}"
    )
    print(
        f"X_validation: "
        f"{data['X_validation'].shape}"
    )
    print(
        f"y_validation: "
        f"{data['y_validation'].shape}"
    )

    print("\nDATA QUALITY CHECKS")
    print(
        "Training sequences contain NaN:",
        np.isnan(data["X_train"]).any(),
    )
    print(
        "Validation sequences contain NaN:",
        np.isnan(data["X_validation"]).any(),
    )
    print(
        "Training sequences contain infinity:",
        np.isinf(data["X_train"]).any(),
    )
    print(
        "Validation sequences contain infinity:",
        np.isinf(data["X_validation"]).any(),
    )

    fixed_cycle_data = data["validation_metadata"][
        data["validation_metadata"]["cycle"] == FIXED_CYCLE
    ]

    print("\nFIXED CYCLE 100 CHECK")
    print(
        f"Validation engines at cycle 100: "
        f"{fixed_cycle_data['unit_number'].nunique()}"
    )

    print("\nFIRST FIVE VALIDATION ENGINES AT CYCLE 100")
    print(
        fixed_cycle_data.head().to_string(index=False)
    )

    print("\nLSTM sequence preparation completed successfully.")


if __name__ == "__main__":
    main()
