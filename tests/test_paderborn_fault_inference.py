import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.application.paderborn_fault_inference import (
    PaderbornFaultInference,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HEALTHY_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "K001"
    / "K001"
    / "N09_M07_F10_K001_1.mat"
)

OUTER_RACE_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "KA01"
    / "KA01"
    / "N09_M07_F10_KA01_1.mat"
)


def main():

    inference = PaderbornFaultInference()

    for recording in [HEALTHY_FILE, OUTER_RACE_FILE]:

        print("\n" + "=" * 60)
        print("TEST RECORDING:", recording.name)

        result = inference.predict_from_file(recording)

        print("Predicted class:", result["predicted_class"])
        print("Classification:", result["classification"])
        print("Confidence:", round(result["confidence"], 4))

        print("\nClass probabilities:")

        for name, probability in result[
            "class_probabilities"
        ].items():
            print(f"{name}: {probability:.4f}")

        print("Sampling rate:", result["sampling_rate_hz"])
        print("Samples:", result["sample_count"])

        assert len(result["class_probabilities"]) == 4
        assert abs(sum(result["class_probabilities"].values()) - 1) < 1e-6

    print("\nAll inference checks completed.")


if __name__ == "__main__":
    main()
