
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.extract_all_paderborn_features import (
    load_vibration,
    extract_features,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "deployment"
    / "paderborn"
    / "fault_random_forest.joblib"
)


# ============================================================
# PADERBORN FAULT DIAGNOSIS INFERENCE
# ============================================================

class PaderbornFaultInference:

    def __init__(self, model_path=MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Fault diagnosis model not found: {model_path}"
            )

        # Load deployment artifact.
        self.artifact = joblib.load(model_path)

        self.model = self.artifact["model"]
        self.features = self.artifact["features"]
        self.class_names = self.artifact["class_names"]

        self.expected_classes = [0, 1, 2, 3]

        # Validate model configuration.
        if len(self.features) != 29:
            raise ValueError(
                f"Expected 29 features, found {len(self.features)}."
            )

        if sorted(self.model.classes_.tolist()) != self.expected_classes:
            raise ValueError(
                "The saved model does not contain all four fault classes."
            )

        if self.model.n_features_in_ != len(self.features):
            raise ValueError(
                "Model feature count does not match artifact feature list."
            )

        if set(self.class_names.keys()) != set(self.expected_classes):
            raise ValueError(
                "Class mapping does not contain all four fault classes."
            )

        print("Paderborn Fault Diagnosis Inference Loaded")
        print(f"Model: Random Forest")
        print(f"Features: {len(self.features)}")
        print(f"Classes: {self.expected_classes}")

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    def extract_recording_features(self, file_path):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Recording not found: {file_path}"
            )

        if file_path.suffix.lower() != ".mat":
            raise ValueError(
                "Only MATLAB .mat recordings are supported."
            )

        # Use the exact research preprocessing pipeline.
        signal, sampling_rate, timestamps = load_vibration(
            file_path
        )

        extracted = extract_features(
            signal,
            sampling_rate,
            timestamps,
        )

        # Check that all expected features exist.
        missing_features = [
            name
            for name in self.features
            if name not in extracted
        ]

        if missing_features:
            raise ValueError(
                f"Missing extracted features: {missing_features}"
            )

        # Preserve the exact feature order and names.
        feature_values = {
            name: extracted[name]
            for name in self.features
        }

        feature_df = pd.DataFrame(
            [feature_values],
            columns=self.features,
        ).astype(float)

        # Validate numerical features.
        if not np.isfinite(
            feature_df.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Extracted features contain non-finite values."
            )

        return (
            feature_df,
            sampling_rate,
            len(signal),
        )

    # ========================================================
    # SINGLE RECORDING PREDICTION
    # ========================================================

    def predict_from_file(self, file_path, bearing_id=None):

        file_path = Path(file_path)

        X, sampling_rate, sample_count = (
            self.extract_recording_features(file_path)
        )

        # Predict probabilities for all four classes.
        probabilities = self.model.predict_proba(X)[0]

        probability_by_class = {
            int(class_id): float(probability)
            for class_id, probability in zip(
                self.model.classes_,
                probabilities,
            )
        }

        predicted_label = int(
            self.model.predict(X)[0]
        )

        predicted_class = self.class_names[predicted_label]

        confidence = probability_by_class[predicted_label]

        class_probabilities = {
            self.class_names[class_id]: probability
            for class_id, probability in probability_by_class.items()
        }

        return {
            "bearing_id": (
                str(bearing_id)
                if bearing_id is not None
                else None
            ),

            "recording_name": file_path.stem,

            "model": "Random Forest Classifier",

            "predicted_label": predicted_label,

            "predicted_class": predicted_class,

            "classification": (
                predicted_class.replace("_", " ").title()
            ),

            "confidence": float(confidence),

            "class_probabilities": class_probabilities,

            "sampling_rate_hz": float(sampling_rate),

            "sample_count": int(sample_count),

            "features_used": self.features,
        }

    # ========================================================
    # MULTIPLE RECORDINGS / BEARING-LEVEL PREDICTION
    # ========================================================

    def predict_from_files(self, file_paths, bearing_id=None):

        file_paths = list(file_paths)

        if not file_paths:
            raise ValueError(
                "At least one recording is required."
            )

        # Generate one prediction per recording.
        recording_results = [
            self.predict_from_file(
                file_path=file_path,
                bearing_id=bearing_id,
            )
            for file_path in file_paths
        ]

        # Aggregate mean probabilities per bearing.
        class_names = list(self.class_names.values())

        mean_probabilities = {}

        for class_name in class_names:

            mean_probabilities[class_name] = float(
                np.mean([
                    result["class_probabilities"][class_name]
                    for result in recording_results
                ])
            )

        # Select the class with the highest mean probability.
        predicted_class = max(
            mean_probabilities,
            key=mean_probabilities.get,
        )

        predicted_label = next(
            class_id
            for class_id, name in self.class_names.items()
            if name == predicted_class
        )

        confidence = mean_probabilities[predicted_class]

        return {
            "bearing_id": (
                str(bearing_id)
                if bearing_id is not None
                else None
            ),

            "model": "Random Forest Classifier",

            "predicted_label": int(predicted_label),

            "predicted_class": predicted_class,

            "classification": (
                predicted_class.replace("_", " ").title()
            ),

            "confidence": float(confidence),

            "class_probabilities": mean_probabilities,

            "recording_count": len(recording_results),

            "recordings": recording_results,

            "aggregation": (
                "Mean recording-level probabilities per bearing"
            ),
        }
