
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
)

LABEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_bearing_labels.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

METADATA_PATH = OUTPUT_DIR / "paderborn_recording_metadata.csv"

FAILURE_PATH = OUTPUT_DIR / "paderborn_unreadable_recordings.csv"


# ============================================================
# MATLAB STRUCTURE HELPER
# ============================================================

def _get_field(obj, field_name):
    """Safely retrieve a field from a MATLAB struct."""

    if hasattr(obj, field_name):
        return getattr(obj, field_name)

    if isinstance(obj, dict):
        return obj[field_name]

    raise KeyError(
        f"Field '{field_name}' not found in MATLAB structure."
    )


# ============================================================
# LOAD ONE PADERBORN RECORDING
# ============================================================

def load_paderborn_recording(file_path):
    """
    Load one Paderborn MATLAB recording.

    Extracts:
    - Vibration signal
    - Original timestamps
    - Bearing and recording identifiers
    - Operating condition
    - Sampling information
    - Signal statistics
    """

    file_path = Path(file_path)

    mat_data = loadmat(
        file_path,
        squeeze_me=True,
        struct_as_record=False,
    )

    variable_name = file_path.stem

    if variable_name not in mat_data:
        raise KeyError(
            f"MATLAB variable '{variable_name}' not found."
        )

    recording = mat_data[variable_name]

    x_data = _get_field(recording, "X")
    y_data = _get_field(recording, "Y")

    # Find the vibration channel.
    vibration_channel = None

    for channel in np.atleast_1d(y_data):

        channel_name = str(
            _get_field(channel, "Name")
        )

        if channel_name == "vibration_1":
            vibration_channel = channel
            break

    if vibration_channel is None:
        raise ValueError(
            "vibration_1 channel not found."
        )

    signal = np.asarray(
        _get_field(vibration_channel, "Data"),
        dtype=np.float64,
    ).reshape(-1)

    # MATLAB XIndex uses one-based indexing.
    x_index = int(
        _get_field(vibration_channel, "XIndex")
    )

    x_structures = np.atleast_1d(x_data)

    if x_index < 1 or x_index > len(x_structures):
        raise IndexError(
            f"Invalid XIndex: {x_index}"
        )

    time_structure = x_structures[x_index - 1]

    timestamps = np.asarray(
        _get_field(time_structure, "Data"),
        dtype=np.float64,
    ).reshape(-1)

    # Validate signal and timestamps.
    if signal.size == 0:
        raise ValueError("Empty vibration signal.")

    if timestamps.size == 0:
        raise ValueError("Empty timestamp array.")

    if signal.size != timestamps.size:
        raise ValueError(
            "Signal and timestamp lengths do not match."
        )

    if not np.isfinite(signal).all():
        raise ValueError(
            "Vibration signal contains NaN or infinity."
        )

    if not np.isfinite(timestamps).all():
        raise ValueError(
            "Timestamps contain NaN or infinity."
        )

    time_differences = np.diff(timestamps)

    if np.any(time_differences <= 0):
        raise ValueError(
            "Timestamps are not strictly increasing."
        )

    # Sampling information.
    mean_interval = float(np.mean(time_differences))
    median_interval = float(np.median(time_differences))

    mean_sampling_rate = (
        1.0 / mean_interval
        if mean_interval > 0
        else np.nan
    )

    median_sampling_rate = (
        1.0 / median_interval
        if median_interval > 0
        else np.nan
    )

    duration = float(
        timestamps[-1] - timestamps[0]
    )

    # Signal statistics.
    signal_mean = float(np.mean(signal))
    signal_std = float(np.std(signal))
    signal_rms = float(np.sqrt(np.mean(signal ** 2)))

    # Example filename:
    # N09_M07_F10_K001_1.mat
    filename_parts = file_path.stem.split("_")

    if len(filename_parts) < 5:
        raise ValueError(
            f"Unexpected recording filename: {file_path.name}"
        )

    operating_condition = "_".join(filename_parts[:3])
    bearing_id = filename_parts[3]

    return {
        "bearing_id": bearing_id,
        "recording_id": file_path.stem,
        "operating_condition": operating_condition,
        "file_path": str(file_path),
        "sample_count": int(signal.size),
        "duration_seconds": duration,
        "mean_sampling_rate_hz": mean_sampling_rate,
        "median_sampling_rate_hz": median_sampling_rate,
        "signal_mean": signal_mean,
        "signal_std": signal_std,
        "signal_rms": signal_rms,
        "signal_min": float(np.min(signal)),
        "signal_max": float(np.max(signal)),
        "signal": signal,
        "timestamps": timestamps,
    }


# ============================================================
# BUILD METADATA FOR ALL RECORDINGS
# ============================================================

def build_paderborn_metadata():
    """
    Process all Paderborn recordings.

    Successfully loaded recordings are saved to the metadata CSV.
    Unreadable recordings are recorded separately with error details.
    """

    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"Paderborn data directory not found: {DATA_ROOT}"
        )

    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Bearing label file not found: {LABEL_PATH}"
        )

    labels = pd.read_csv(LABEL_PATH)

    required_label_columns = {
        "bearing_id",
        "health_label",
        "damage_origin",
        "fault_location",
        "class_label",
    }

    missing_columns = (
        required_label_columns - set(labels.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing label columns: {sorted(missing_columns)}"
        )

    if labels["bearing_id"].duplicated().any():
        raise ValueError(
            "Duplicate bearing IDs found in label CSV."
        )

    records = []
    failures = []

    total_discovered = 0

    bearing_folders = sorted(
        folder
        for folder in DATA_ROOT.iterdir()
        if folder.is_dir()
    )

    print("Starting Paderborn metadata generation...")
    print(f"Bearing folders found: {len(bearing_folders)}")

    for bearing_folder in bearing_folders:

        bearing_id = bearing_folder.name

        bearing_labels = labels[
            labels["bearing_id"] == bearing_id
        ]

        if len(bearing_labels) != 1:
            raise ValueError(
                f"Expected exactly one label for {bearing_id}; "
                f"found {len(bearing_labels)}."
            )

        label = bearing_labels.iloc[0]

        mat_files = sorted(
            bearing_folder.rglob("*.mat")
        )

        print(
            f"\nProcessing {bearing_id}: "
            f"{len(mat_files)} recordings"
        )

        for file_path in mat_files:

            total_discovered += 1

            try:
                recording = load_paderborn_recording(
                    file_path
                )

                # Do not store large raw signal arrays in metadata.
                row = {
                    key: value
                    for key, value in recording.items()
                    if key not in {"signal", "timestamps"}
                }

                # Attach bearing-level labels.
                row.update({
                    "health_label": int(
                        label["health_label"]
                    ),
                    "damage_origin": str(
                        label["damage_origin"]
                    ),
                    "fault_location": str(
                        label["fault_location"]
                    ),
                    "class_label": int(
                        label["class_label"]
                    ),
                })

                records.append(row)

            except Exception as error:

                failure_record = {
                    "bearing_id": bearing_id,
                    "file_path": str(file_path),
                    "recording_id": file_path.stem,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                }

                failures.append(failure_record)

                print(
                    f"UNREADABLE: {file_path.name} "
                    f"| {type(error).__name__}: {error}"
                )

    # Build metadata DataFrame.
    metadata = pd.DataFrame(records)

    if metadata.empty:
        raise ValueError(
            "No readable Paderborn recordings were found."
        )

    # Check duplicate recording IDs.
    if metadata["recording_id"].duplicated().any():
        duplicates = metadata.loc[
            metadata["recording_id"].duplicated(),
            "recording_id",
        ].tolist()

        raise ValueError(
            f"Duplicate recording IDs detected: {duplicates[:10]}"
        )

    # Save output files.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata.to_csv(
        METADATA_PATH,
        index=False,
    )

    failure_columns = [
        "bearing_id",
        "file_path",
        "recording_id",
        "error_type",
        "error_message",
    ]

    failure_df = pd.DataFrame(
        failures,
        columns=failure_columns,
    )

    failure_df.to_csv(
        FAILURE_PATH,
        index=False,
    )

    # Final summary.
    print("\n" + "=" * 60)
    print("PADERBORN METADATA GENERATION COMPLETE")
    print("=" * 60)

    print(f"Total MAT files discovered: {total_discovered}")
    print(f"Successfully processed: {len(metadata)}")
    print(f"Unreadable recordings: {len(failures)}")

    print(
        f"Unique bearings: "
        f"{metadata['bearing_id'].nunique()}"
    )

    print(
        f"Unique operating conditions: "
        f"{metadata['operating_condition'].nunique()}"
    )

    print("\nHealth label distribution:")
    print(
        metadata["health_label"]
        .value_counts()
        .sort_index()
    )

    print("\nFault location distribution:")
    print(
        metadata["fault_location"]
        .value_counts()
    )

    print("\nDamage origin distribution:")
    print(
        metadata["damage_origin"]
        .value_counts()
    )

    print(f"\nMetadata saved to:\n{METADATA_PATH}")
    print(f"\nFailure log saved to:\n{FAILURE_PATH}")

    return metadata


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    metadata_df = build_paderborn_metadata()

    print("\nFirst five metadata records:")
    print(
        metadata_df.head().to_string(index=False)
    )
