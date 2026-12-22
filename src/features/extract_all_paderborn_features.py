
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.stats import kurtosis, skew
from scipy.signal import welch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "paderborn_recording_metadata.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "paderborn_all_features.csv"
)

FAILURE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "paderborn_feature_extraction_errors.csv"
)

BAND_EDGES = [
    0, 500, 1000, 2000, 5000, 10000, 20000, 32000, 40000

]

N_PER_SEGMENT = 8192


def load_vibration(file_path):

    file_path = Path(file_path)

    data = loadmat(
        file_path,
        squeeze_me=True,
        struct_as_record=False,
    )

    recording = data[file_path.stem]

    channels = np.atleast_1d(recording.Y)

    vibration = next(
        channel for channel in channels
        if str(channel.Name) == "vibration_1"
    )

    signal = np.asarray(
        vibration.Data, dtype=np.float64
    ).reshape(-1)

    x_data = np.atleast_1d(recording.X)

    timestamps = np.asarray(
        x_data[int(vibration.XIndex) - 1].Data,
        dtype=np.float64,
    ).reshape(-1)

    if len(signal) != len(timestamps):
        raise ValueError("Signal/timestamp length mismatch.")

    if len(signal) < N_PER_SEGMENT:
        raise ValueError("Recording is too short for Welch analysis.")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite values.")

    if not np.isfinite(timestamps).all():
        raise ValueError("Timestamps contain non-finite values.")

    intervals = np.diff(timestamps)

    if np.any(intervals <= 0):
        raise ValueError("Timestamps are not strictly increasing.")

    # Resample by interpolation onto a uniform time grid.
    uniform_time = np.linspace(
        timestamps[0],
        timestamps[-1],
        len(timestamps),
    )

    uniform_signal = np.interp(
        uniform_time,
        timestamps,
        signal,
    )

    sampling_rate = 1.0 / np.mean(
        np.diff(uniform_time)
    )

    return uniform_signal, sampling_rate, timestamps


def extract_features(signal, sampling_rate, timestamps):

    # -------------------------------
    # Time-domain features
    # -------------------------------

    rms = float(np.sqrt(np.mean(signal ** 2)))
    std = float(np.std(signal))
    peak = float(np.max(np.abs(signal)))
    peak_to_peak = float(np.ptp(signal))

    crest_factor = (
        peak / rms if rms > 0 else np.nan
    )

    time_features = {
        "sample_count": len(signal),
        "duration_seconds": float(
            timestamps[-1] - timestamps[0]
        ),
        "sampling_rate_hz": sampling_rate,
        "signal_mean": float(np.mean(signal)),
        "rms": rms,
        "standard_deviation": std,
        "peak_amplitude": peak,
        "peak_to_peak": peak_to_peak,
        "kurtosis": float(
            kurtosis(signal, fisher=True, bias=False)
        ),
        "skewness": float(
            skew(signal, bias=False)
        ),
        "crest_factor": crest_factor,
    }

    # -------------------------------
    # Frequency-domain features
    # -------------------------------

    centered_signal = signal - np.mean(signal)

    frequencies, psd = welch(
        centered_signal,
        fs=sampling_rate,
        window="hann",
        nperseg=N_PER_SEGMENT,
        noverlap=N_PER_SEGMENT // 2,
        detrend="constant",
        scaling="density",
    )

    df = float(frequencies[1] - frequencies[0])

    # Dominant frequency, excluding DC.
    dominant_index = np.argmax(psd[1:]) + 1
    dominant_frequency = float(
        frequencies[dominant_index]
    )

    total_power = float(np.sum(psd) * df)

    if total_power <= 0:
        raise ValueError("Non-positive spectral power.")

    spectral_weights = psd / np.sum(psd)

    spectral_centroid = float(
        np.sum(frequencies * spectral_weights)
    )

    spectral_bandwidth = float(
        np.sqrt(
            np.sum(
                ((frequencies - spectral_centroid) ** 2)
                * spectral_weights
            )
        )
    )

    positive_weights = spectral_weights[
        spectral_weights > 0
    ]

    spectral_entropy = float(
        -np.sum(
            positive_weights * np.log2(positive_weights)
        )
    )

    frequency_features = {
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": spectral_centroid,
        "spectral_bandwidth_hz": spectral_bandwidth,
        "spectral_entropy": spectral_entropy,
        "total_spectral_power": total_power,
    }

    # -------------------------------
    # Frequency-band energy
    # -------------------------------

    band_features = {}

    for low, high in zip(
        BAND_EDGES[:-1],
        BAND_EDGES[1:],
    ):

        mask = (
            (frequencies >= low)
            & (frequencies < high)
        )

        band_power = float(
            np.sum(psd[mask]) * df
        )

        band_name = f"{low}_{high}hz"

        band_features[
            f"band_power_{band_name}"
        ] = band_power

        band_features[
            f"band_power_ratio_{band_name}"
        ] = band_power / total_power

    return {
        **time_features,
        **frequency_features,
        **band_features,
    }


def main():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    metadata = pd.read_csv(METADATA_PATH)

    print("PADERBORN FULL FEATURE EXTRACTION")
    print("=" * 60)
    print("Metadata recordings:", len(metadata))
    print("Bearing IDs:", metadata["bearing_id"].nunique())

    records = []
    failures = []

    for index, row in metadata.iterrows():

        file_path = Path(row["file_path"])

        try:
            signal, sampling_rate, timestamps = (
                load_vibration(file_path)
            )

            features = extract_features(
                signal,
                sampling_rate,
                timestamps,
            )

            record = {
                "bearing_id": row["bearing_id"],
                "recording_id": row["recording_id"],
                "operating_condition": row["operating_condition"],
                "health_label": int(row["health_label"]),
                "damage_origin": row["damage_origin"],
                "fault_location": row["fault_location"],
                "class_label": int(row["class_label"]),
                **features,
            }

            records.append(record)

        except Exception as error:

            failures.append({
                "bearing_id": row["bearing_id"],
                "recording_id": row["recording_id"],
                "file_path": str(file_path),
                "error_type": type(error).__name__,
                "error_message": str(error),
            })

        processed = index + 1

        if processed % 100 == 0 or processed == len(metadata):
            print(
                f"Progress: {processed}/{len(metadata)} "
                f"| Successful: {len(records)} "
                f"| Errors: {len(failures)}"
            )

    feature_df = pd.DataFrame(records)

    if feature_df.empty:
        raise ValueError("No features were extracted.")

    if feature_df["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording IDs found.")

    # Save results.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    failure_df = pd.DataFrame(
        failures,
        columns=[
            "bearing_id",
            "recording_id",
            "file_path",
            "error_type",
            "error_message",
        ],
    )

    failure_df.to_csv(
        FAILURE_PATH,
        index=False,
    )

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION FINISHED")
    print("=" * 60)

    print("Metadata input:", len(metadata))
    print("Successfully processed:", len(feature_df))
    print("Feature extraction errors:", len(failure_df))
    print("Unique bearings:", feature_df["bearing_id"].nunique())
    print(
        "Unique operating conditions:",
        feature_df["operating_condition"].nunique()
    )
    print("Number of features:", len(feature_df.columns))

    print("\nHealth label distribution:")
    print(feature_df["health_label"].value_counts().sort_index())

    print("\nFault location distribution:")
    print(feature_df["fault_location"].value_counts())

    print("\nOutput saved:")
    print(OUTPUT_PATH.resolve())

    print("\nError log saved:")
    print(FAILURE_PATH.resolve())


if __name__ == "__main__":
    main()
