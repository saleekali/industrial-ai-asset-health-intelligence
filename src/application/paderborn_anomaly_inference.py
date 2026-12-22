
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.extract_all_paderborn_features import (
    load_vibration,
    extract_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "paderborn_anomaly_svm.joblib"
)


class PaderbornAnomalyInference:

    def __init__(self, model_path=MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Anomaly model not found: {model_path}"
            )

        self.artifact = joblib.load(model_path)

        self.model = self.artifact["model"]
        self.scaler = self.artifact["scaler"]
        self.features = self.artifact["features"]
        self.threshold = self.artifact["threshold"]

        if len(self.features) != 8:
            raise ValueError(
                "Expected exactly 8 model features."
            )

    def predict_from_file(self, file_path, bearing_id=None):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Recording not found: {file_path}"
            )

        if file_path.suffix.lower() != ".mat":
            raise ValueError(
                "Only MATLAB .mat recordings are supported."
            )

        # Use the exact research preprocessing.
        signal, sampling_rate, timestamps = load_vibration(
            file_path
        )

        extracted = extract_features(
            signal,
            sampling_rate,
            timestamps,
        )

        feature_values = {
            name: extracted[name]
            for name in self.features
        }

        feature_df = pd.DataFrame(
            [feature_values],
            columns=self.features,
        )

        X = feature_df.to_numpy(dtype=float)

        if not np.isfinite(X).all():
            raise ValueError(
                "Extracted features contain non-finite values."
            )

        # Apply the exact saved training scaler.
        X_scaled = self.scaler.transform(X)

        # Higher score means more anomalous.
        anomaly_score = float(
            -self.model.decision_function(X_scaled)[0]
        )

        predicted_label = int(
            anomaly_score > self.threshold
        )

        return {
            "bearing_id": (
                str(bearing_id)
                if bearing_id is not None
                else None
            ),
            "recording_name": file_path.stem,
            "model": "One-Class SVM (RBF)",
            "anomaly_score": anomaly_score,
            "threshold": float(self.threshold),
            "predicted_label": predicted_label,
            "classification": (
                "ANOMALY"
                if predicted_label == 1
                else "HEALTHY"
            ),
            "sampling_rate_hz": float(sampling_rate),
            "sample_count": int(len(signal)),
            "features_used": self.features,
        }
