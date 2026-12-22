
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_paderborn import load_paderborn_recording


PREDICTION_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "paderborn_model_comparison"
    / "all_bearing_predictions.csv"
)

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "paderborn_shared_error_signal_analysis"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "shared_error_signals"
)

CONDITIONS = [
    "N09_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
    "N15_M07_F10",
]

CLASS_NAMES = {
    0: "healthy",
    1: "outer_race",
    2: "inner_race",
    3: "combined_inner_outer",
}

MODEL_COLUMNS = [
    "random_forest_prediction",
    "xgboost_prediction",
    "cnn_prediction",
]

# Common frequency grid for comparing spectra.
COMMON_FREQUENCIES = np.linspace(0, 32000, 4097)

N_PER_SEGMENT = 8192


def get_bearing_recordings(bearing_id, condition):
    bearing_folder = DATA_ROOT / bearing_id

    if not bearing_folder.exists():
        raise FileNotFoundError(bearing_folder)

    files = sorted(
        bearing_folder.rglob(f"{condition}_{bearing_id}_*.mat")
    )

    return files


def load_recording_spectrum(file_path):
    record = load_paderborn_recording(file_path)

    signal = np.asarray(record["signal"], dtype=np.float64)
    timestamps = np.asarray(record["timestamps"], dtype=np.float64)

    if len(signal) != len(timestamps):
        raise ValueError("Signal and timestamps have different lengths.")

    if len(signal) < N_PER_SEGMENT:
        raise ValueError(
            f"Recording too short for Welch analysis: {file_path.name}"
        )

    # Reconstruct a uniform time grid while preserving the original
    # recording duration and number of samples.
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

    sampling_rate = 1.0 / np.mean(np.diff(uniform_time))

    frequencies, power = welch(
        uniform_signal,
        fs=sampling_rate,
        window="hann",
        nperseg=N_PER_SEGMENT,
        noverlap=N_PER_SEGMENT // 2,
        scaling="density",
    )

    # Interpolate each spectrum onto the same frequency grid.
    common_power = np.interp(
        COMMON_FREQUENCIES,
        frequencies,
        power,
        left=0.0,
        right=0.0,
    )

    return {
        "signal": uniform_signal,
        "duration": uniform_time[-1] - uniform_time[0],
        "sampling_rate": sampling_rate,
        "rms": float(np.sqrt(np.mean(uniform_signal ** 2))),
        "frequencies": COMMON_FREQUENCIES,
        "power": common_power,
    }


def analyse_bearing_condition(bearing_id, condition):
    files = get_bearing_recordings(bearing_id, condition)

    if not files:
        raise FileNotFoundError(
            f"No recordings for {bearing_id}, {condition}"
        )

    spectra = []
    recording_details = []
    errors = []

    for file_path in files:
        try:
            result = load_recording_spectrum(file_path)

            spectra.append(result["power"])

            recording_details.append({
                "file": file_path.name,
                "signal": result["signal"],
                "rms": result["rms"],
                "duration": result["duration"],
                "sampling_rate": result["sampling_rate"],
            })

        except Exception as exc:
            errors.append({
                "bearing_id": bearing_id,
                "condition": condition,
                "file": file_path.name,
                "error": str(exc),
            })

    if not recording_details:
        raise RuntimeError(
            f"No readable recordings for {bearing_id}, {condition}"
        )

    # Each bearing gets one median spectrum, regardless of its
    # number of readable recordings.
    median_spectrum = np.median(
        np.asarray(spectra),
        axis=0,
    )

    # Representative waveform: the recording closest to the
    # median RMS for this bearing and operating condition.
    median_rms = np.median([
        item["rms"] for item in recording_details
    ])

    representative = min(
        recording_details,
        key=lambda item: abs(item["rms"] - median_rms),
    )

    return {
        "bearing_id": bearing_id,
        "condition": condition,
        "recording_count": len(recording_details),
        "median_rms": float(median_rms),
        "median_spectrum": median_spectrum,
        "representative_signal": representative["signal"],
        "representative_rms": representative["rms"],
        "representative_duration": representative["duration"],
        "median_sampling_rate": float(np.median([
            item["sampling_rate"] for item in recording_details
        ])),
        "errors": errors,
    }


def spectrum_metrics(power):
    non_dc = COMMON_FREQUENCIES > 0

    frequencies = COMMON_FREQUENCIES[non_dc]
    values = power[non_dc]

    peak_frequency = float(frequencies[np.argmax(values)])

    total_power = float(np.trapezoid(
        values,
        frequencies,
    ))

    if total_power > 0:
        centroid = float(
            np.trapezoid(frequencies * values, frequencies)
            / total_power
        )
    else:
        centroid = float("nan")

    return {
        "dominant_frequency_hz": peak_frequency,
        "spectral_centroid_hz": centroid,
        "spectral_power": total_power,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTION_PATH)

    predictions["correct_model_count"] = sum(
        predictions[column] == predictions["actual_class"]
        for column in MODEL_COLUMNS
    )

    difficult = predictions[
        predictions["correct_model_count"] == 0
    ].copy()

    controls = predictions[
        predictions["correct_model_count"] > 0
    ].copy()

    if len(difficult) != 7:
        raise ValueError(
            f"Expected 7 difficult bearings, found {len(difficult)}"
        )

    all_errors = []
    metric_rows = []
    plot_count = 0

    print("\nRAW SIGNAL AND FREQUENCY ANALYSIS")
    print("=" * 75)

    for _, target in difficult.iterrows():
        bearing_id = target["bearing_id"]
        actual_class = int(target["actual_class"])
        class_name = CLASS_NAMES[actual_class]

        control_ids = sorted(
            controls.loc[
                controls["actual_class"] == actual_class,
                "bearing_id",
            ].tolist()
        )

        print(f"\n{bearing_id} | {class_name}")
        print("Comparison bearings:", control_ids)

        if not control_ids:
            print("No same-class comparison bearings. Skipping.")
            continue

        for condition in CONDITIONS:
            print(f"  Processing {condition}...")

            target_result = analyse_bearing_condition(
                bearing_id,
                condition,
            )

            control_results = []

            for control_id in control_ids:
                try:
                    result = analyse_bearing_condition(
                        control_id,
                        condition,
                    )
                    control_results.append(result)
                    all_errors.extend(result["errors"])

                except Exception as exc:
                    all_errors.append({
                        "bearing_id": control_id,
                        "condition": condition,
                        "file": "",
                        "error": str(exc),
                    })

            all_errors.extend(target_result["errors"])

            if not control_results:
                print("    No readable comparison signals.")
                continue

            # Equal weighting: one median spectrum per bearing.
            control_spectra = np.asarray([
                result["median_spectrum"]
                for result in control_results
            ])

            control_median_spectrum = np.median(
                control_spectra,
                axis=0,
            )

            target_metrics = spectrum_metrics(
                target_result["median_spectrum"]
            )

            control_metrics = spectrum_metrics(
                control_median_spectrum
            )

            metric_rows.append({
                "difficult_bearing": bearing_id,
                "actual_fault": class_name,
                "operating_condition": condition,
                "target_recordings": target_result["recording_count"],
                "comparison_bearing_count": len(control_results),
                "comparison_bearings": ", ".join(
                    result["bearing_id"] for result in control_results
                ),
                "target_rms": target_result["median_rms"],
                "comparison_median_rms": float(np.median([
                    result["median_rms"] for result in control_results
                ])),
                "target_dominant_frequency_hz": (
                    target_metrics["dominant_frequency_hz"]
                ),
                "comparison_dominant_frequency_hz": (
                    control_metrics["dominant_frequency_hz"]
                ),
                "target_spectral_centroid_hz": (
                    target_metrics["spectral_centroid_hz"]
                ),
                "comparison_spectral_centroid_hz": (
                    control_metrics["spectral_centroid_hz"]
                ),
                "target_spectral_power": (
                    target_metrics["spectral_power"]
                ),
                "comparison_spectral_power": (
                    control_metrics["spectral_power"]
                ),
            })

            # Time-domain waveform plot.
            target_signal = target_result["representative_signal"]

            representative_control = min(
                control_results,
                key=lambda result: abs(
                    result["median_rms"]
                    - np.median([
                        item["median_rms"]
                        for item in control_results
                    ])
                ),
            )

            control_signal = representative_control[
                "representative_signal"
            ]

            # Display first 0.1 seconds to show waveform detail.
            target_count = min(
                len(target_signal),
                int(target_result["median_sampling_rate"] * 0.1),
            )

            control_count = min(
                len(control_signal),
                int(representative_control["median_sampling_rate"] * 0.1),
            )

            target_time = (
                np.arange(target_count)
                / target_result["median_sampling_rate"]
            )

            control_time = (
                np.arange(control_count)
                / representative_control["median_sampling_rate"]
            )

            fig, axes = plt.subplots(2, 1, figsize=(12, 8))

            axes[0].plot(
                target_time,
                target_signal[:target_count],
                linewidth=0.7,
                label=f"Difficult bearing: {bearing_id}",
            )

            axes[0].plot(
                control_time,
                control_signal[:control_count],
                linewidth=0.7,
                alpha=0.75,
                label=f"Comparison: {representative_control['bearing_id']}",
            )

            axes[0].set_title(
                f"Representative vibration waveform | {condition}"
            )
            axes[0].set_xlabel("Time (seconds)")
            axes[0].set_ylabel("Amplitude")
            axes[0].legend()
            axes[0].grid(alpha=0.25)

            # Plot PSD in dB relative to 1 signal-unit squared per Hz.
            epsilon = 1e-20

            target_db = 10 * np.log10(
                target_result["median_spectrum"] + epsilon
            )

            control_db = 10 * np.log10(
                control_median_spectrum + epsilon
            )

            axes[1].plot(
                COMMON_FREQUENCIES,
                target_db,
                label=f"Difficult bearing: {bearing_id}",
                linewidth=1,
            )

            axes[1].plot(
                COMMON_FREQUENCIES,
                control_db,
                label="Median of comparison bearings",
                linewidth=1,
            )

            axes[1].set_title("Median vibration power spectral density")
            axes[1].set_xlabel("Frequency (Hz)")
            axes[1].set_ylabel("Power spectral density (dB)")
            axes[1].legend()
            axes[1].grid(alpha=0.25)

            fig.suptitle(
                f"{bearing_id} vs same-fault comparison | {class_name}"
            )

            fig.tight_layout()

            figure_path = (
                FIGURE_DIR
                / f"{bearing_id}_{condition}.png"
            )

            fig.savefig(
                figure_path,
                dpi=160,
                bbox_inches="tight",
            )

            plt.close(fig)
            plot_count += 1

    metrics_df = pd.DataFrame(metric_rows)

    metrics_df.to_csv(
        OUTPUT_DIR / "signal_frequency_comparison.csv",
        index=False,
    )

    pd.DataFrame(all_errors).to_csv(
        OUTPUT_DIR / "signal_loading_errors.csv",
        index=False,
    )

    print("\nSPECTRAL COMPARISON SUMMARY")
    print("=" * 75)

    if not metrics_df.empty:
        print(
            metrics_df[
                [
                    "difficult_bearing",
                    "operating_condition",
                    "target_dominant_frequency_hz",
                    "comparison_dominant_frequency_hz",
                    "target_rms",
                    "comparison_median_rms",
                ]
            ].round(3).to_string(index=False)
        )

    print("\nSuccessful comparison plots:", plot_count)
    print("Signal loading errors:", len(all_errors))
    print("Saved metrics to:", OUTPUT_DIR)
    print("Saved figures to:", FIGURE_DIR)


if __name__ == "__main__":
    main()

