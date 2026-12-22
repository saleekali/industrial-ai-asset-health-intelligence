
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.stats import kurtosis, skew
from scipy.signal import windows
from scipy.fft import rfft, rfftfreq


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "paderborn" / "extracted"

LABEL_PATH = PROJECT_ROOT / "data" / "processed" / "paderborn_bearing_labels.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

OPERATING_CONDITION = "N09_M07_F10"

SELECTED_BEARINGS = ["K001", "KA04"]


# ============================================================
# LOAD VIBRATION SIGNAL
# ============================================================

def load_vibration(file_path):

    data = loadmat(
        file_path,
        squeeze_me=True,
        struct_as_record=False,
    )

    recording = data[file_path.stem]

    channels = np.atleast_1d(recording.Y)

    vibration_channel = next(
        channel
        for channel in channels
        if str(channel.Name) == "vibration_1"
    )

    signal = np.asarray(
        vibration_channel.Data,
        dtype=np.float64,
    ).reshape(-1)

    x_data = np.atleast_1d(recording.X)

    x_index = int(vibration_channel.XIndex)

    timestamps = np.asarray(
        x_data[x_index - 1].Data,
        dtype=np.float64,
    ).reshape(-1)

    if len(signal) != len(timestamps):
        raise ValueError("Signal and timestamp lengths differ.")

    if len(signal) < 2:
        raise ValueError("Signal is too short.")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite values.")

    if not np.isfinite(timestamps).all():
        raise ValueError("Timestamps contain non-finite values.")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps are not strictly increasing.")

    return signal, timestamps


# ============================================================
# CALCULATE FREQUENCY FEATURES
# ============================================================

def calculate_frequency_features(signal, timestamps):

    # Interpolate onto a uniform time grid.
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

    # Remove the DC component.
    uniform_signal = uniform_signal - np.mean(uniform_signal)

    sampling_rate = 1.0 / np.mean(np.diff(uniform_time))

    # Apply Hann window.
    window = windows.hann(len(uniform_signal))

    windowed_signal = uniform_signal * window

    spectrum = np.abs(rfft(windowed_signal))

    frequencies = rfftfreq(
        len(windowed_signal),
        d=1.0 / sampling_rate,
    )

    # Exclude zero frequency when finding the dominant frequency.
    if len(frequencies) < 2:
        raise ValueError("Insufficient frequency bins.")

    dominant_index = np.argmax(spectrum[1:]) + 1

    dominant_frequency = float(
        frequencies[dominant_index]
    )

    return dominant_frequency


# ============================================================
# EXTRACT STATISTICAL FEATURES
# ============================================================

def extract_features(signal, timestamps):

    rms = float(
        np.sqrt(np.mean(signal ** 2))
    )

    standard_deviation = float(
        np.std(signal)
    )

    peak_to_peak = float(
        np.max(signal) - np.min(signal)
    )

    signal_kurtosis = float(
        kurtosis(signal, fisher=True, bias=False)
    )

    signal_skewness = float(
        skew(signal, bias=False)
    )

    peak_amplitude = float(
        np.max(np.abs(signal))
    )

    crest_factor = (
        peak_amplitude / rms
        if rms > 0
        else np.nan
    )

    dominant_frequency = calculate_frequency_features(
        signal,
        timestamps,
    )

    return {
        "sample_count": len(signal),
        "duration_seconds": float(
            timestamps[-1] - timestamps[0]
        ),
        "mean_sampling_rate_hz": float(
            1.0 / np.mean(np.diff(timestamps))
        ),
        "rms": rms,
        "standard_deviation": standard_deviation,
        "peak_to_peak": peak_to_peak,
        "kurtosis": signal_kurtosis,
        "skewness": signal_skewness,
        "crest_factor": crest_factor,
        "dominant_frequency_hz": dominant_frequency,
    }


# ============================================================
# MAIN FEATURE EXTRACTION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(LABEL_PATH)

    records = []

    for bearing_id in SELECTED_BEARINGS:

        bearing_folder = DATA_ROOT / bearing_id

        files = sorted(
            bearing_folder.rglob(
                f"{OPERATING_CONDITION}_{bearing_id}_*.mat"
            ),
            key=lambda path: int(
                path.stem.rsplit("_", 1)[1]
            ),
        )

        print(f"\n{bearing_id}: {len(files)} recordings found")

        if len(files) != 20:
            raise ValueError(
                f"Expected 20 recordings for {bearing_id}, "
                f"found {len(files)}."
            )

        bearing_label = labels[
            labels["bearing_id"] == bearing_id
        ]

        if len(bearing_label) != 1:
            raise ValueError(
                f"Expected exactly one label for {bearing_id}."
            )

        label = bearing_label.iloc[0]

        for file_path in files:

            signal, timestamps = load_vibration(file_path)

            features = extract_features(
                signal,
                timestamps,
            )

            row = {
                "bearing_id": bearing_id,
                "recording_id": file_path.stem,
                "operating_condition": OPERATING_CONDITION,
                "health_label": int(label["health_label"]),
                "damage_origin": label["damage_origin"],
                "fault_location": label["fault_location"],
                "class_label": int(label["class_label"]),
            }

            row.update(features)

            records.append(row)

            print(
                f"Processed: {file_path.name} "
                f"| RMS: {features['rms']:.4f} "
                f"| Kurtosis: {features['kurtosis']:.4f}"
            )

    # Create feature DataFrame.
    feature_df = pd.DataFrame(records)

    if len(feature_df) != 40:
        raise ValueError(
            f"Expected 40 recordings, got {len(feature_df)}."
        )

    if feature_df["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording IDs detected.")

    # Save feature dataset.
    output_path = (
        OUTPUT_DIR / "paderborn_healthy_damaged_features.csv"
    )

    feature_df.to_csv(
        output_path,
        index=False,
    )

    print("\nFEATURE EXTRACTION COMPLETED")
    print("=" * 60)

    print("Total recordings:", len(feature_df))
    print("Bearings:", feature_df["bearing_id"].nunique())

    print("\nClass distribution:")
    print(feature_df["fault_location"].value_counts())

    feature_columns = [
        "rms",
        "standard_deviation",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",
        "dominant_frequency_hz",
    ]

    print("\nFeature summary:")
    print(
        feature_df.groupby("fault_location")[
            feature_columns
        ].agg(["mean", "std"]).round(4).to_string()
    )

    # --------------------------------------------------------
    # COMPARISON BOXPLOTS
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 14),
    )

    fig.suptitle(
        "Paderborn Bearing Feature Comparison\n"
        "Healthy K001 vs Damaged KA04",
        fontsize=15,
    )

    plot_features = [
        ("rms", "RMS"),
        ("standard_deviation", "Standard Deviation"),
        ("peak_to_peak", "Peak-to-Peak Amplitude"),
        ("kurtosis", "Kurtosis"),
        ("crest_factor", "Crest Factor"),
        ("dominant_frequency_hz", "Dominant Frequency (Hz)"),
    ]

    for ax, (column, title) in zip(
        axes.flat,
        plot_features,
    ):

        healthy_values = feature_df.loc[
            feature_df["health_label"] == 0,
            column,
        ].dropna()

        damaged_values = feature_df.loc[
            feature_df["health_label"] == 1,
            column,
        ].dropna()

        ax.boxplot(
            [healthy_values, damaged_values],
            tick_labels=["Healthy", "Damaged"],
        )

        ax.set_title(title)
        ax.set_ylabel(column)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plot_path = (
        FIGURE_DIR / "paderborn_40_recording_feature_comparison.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print("\nFeature CSV saved:")
    print(output_path.resolve())

    print("\nComparison plot saved:")
    print(plot_path.resolve())


if __name__ == "__main__":
    main()
