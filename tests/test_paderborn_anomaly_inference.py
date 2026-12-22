
from pathlib import Path

import pandas as pd

from src.application.paderborn_anomaly_inference import (
    PaderbornAnomalyInference,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_recording_metadata.csv"
)


def main():

    print("PADERBORN RAW SIGNAL INFERENCE TEST")
    print("=" * 60)

    metadata = pd.read_csv(METADATA_PATH)

    # Select one healthy and one damaged recording.
    healthy = metadata[
        metadata["bearing_id"] == "K001"
    ].iloc[0]

    damaged = metadata[
        metadata["bearing_id"] == "KA01"
    ].iloc[0]

    inference = PaderbornAnomalyInference()

    for row in [healthy, damaged]:

        result = inference.predict_from_file(
            file_path=row["file_path"],
            bearing_id=row["bearing_id"],
        )

        print("\nRecording:", result["recording_name"])
        print("Bearing:", result["bearing_id"])
        print("Actual health label:", int(row["health_label"]))
        print("Predicted classification:", result["classification"])
        print("Anomaly score:", result["anomaly_score"])
        print("Threshold:", result["threshold"])
        print("Sampling rate:", result["sampling_rate_hz"])

    print("\nRAW SIGNAL INFERENCE TEST FINISHED")


if __name__ == "__main__":
    main()
