
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.application.paderborn_anomaly_inference import (
    PaderbornAnomalyInference,
)
from src.application.paderborn_fault_inference import (
    PaderbornFaultInference,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_recording_metadata.csv"
)

FEATURE_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_all_features.csv"
)

SVM_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "paderborn_anomaly_svm.joblib"
)


@pytest.fixture(scope="module")
def metadata():
    if not METADATA_PATH.exists():
        pytest.skip("Paderborn recording metadata unavailable.")
    return pd.read_csv(METADATA_PATH)


@pytest.fixture(scope="module")
def feature_data():
    if not FEATURE_DATA_PATH.exists():
        pytest.skip("Paderborn processed features unavailable.")
    return pd.read_csv(FEATURE_DATA_PATH)


def test_anomaly_inference_loads():
    inference = PaderbornAnomalyInference()
    assert inference is not None


def test_anomaly_inference_on_healthy_and_damaged(
    metadata,
):
    healthy = metadata[
        metadata["bearing_id"] == "K001"
    ]

    damaged = metadata[
        metadata["bearing_id"] == "KA01"
    ]

    if healthy.empty or damaged.empty:
        pytest.skip("Required healthy/damaged recordings unavailable.")

    inference = PaderbornAnomalyInference()

    for row in [healthy.iloc[0], damaged.iloc[0]]:
        file_path = Path(row["file_path"])

        if not file_path.is_absolute():
            file_path = PROJECT_ROOT / file_path

        if not file_path.exists():
            pytest.skip(f"Recording unavailable: {file_path}")

        result = inference.predict_from_file(
            file_path=str(file_path),
            bearing_id=row["bearing_id"],
        )

        assert result["recording_name"]
        assert result["bearing_id"] == row["bearing_id"]
        assert result["classification"] is not None
        assert np.isfinite(float(result["anomaly_score"]))
        assert np.isfinite(float(result["threshold"]))
        assert float(result["sampling_rate_hz"]) > 0


def test_fault_inference_loads():
    inference = PaderbornFaultInference()
    assert inference is not None


def test_fault_inference_probability_outputs():
    healthy_file = (
        PROJECT_ROOT
        / "data/raw/paderborn/extracted/K001/K001/"
        / "N09_M07_F10_K001_1.mat"
    )

    damaged_file = (
        PROJECT_ROOT
        / "data/raw/paderborn/extracted/KA01/KA01/"
        / "N09_M07_F10_KA01_1.mat"
    )

    if not healthy_file.exists() or not damaged_file.exists():
        pytest.skip("Required Paderborn MAT recordings unavailable.")

    inference = PaderbornFaultInference()

    for recording in [healthy_file, damaged_file]:
        result = inference.predict_from_file(recording)

        probabilities = result["class_probabilities"]

        assert len(probabilities) == 4

        values = np.asarray(
            list(probabilities.values()),
            dtype=float,
        )

        assert np.isfinite(values).all()
        assert np.all(values >= 0)
        assert np.all(values <= 1)
        assert abs(values.sum() - 1.0) < 1e-6

        assert result["predicted_class"] is not None
        assert result["classification"] is not None
        assert float(result["sampling_rate_hz"]) > 0
        assert int(result["sample_count"]) > 0


def test_svm_deployment_artifact_loads():
    if not SVM_MODEL_PATH.exists():
        pytest.skip("Paderborn SVM deployment artifact unavailable.")

    artifact = joblib.load(SVM_MODEL_PATH)

    assert "model" in artifact
    assert "scaler" in artifact
    assert "features" in artifact
    assert "threshold" in artifact

    assert len(artifact["features"]) > 0
    assert np.isfinite(float(artifact["threshold"]))


def test_svm_deployment_produces_finite_scores(
    feature_data,
):
    if not SVM_MODEL_PATH.exists():
        pytest.skip("Paderborn SVM deployment artifact unavailable.")

    artifact = joblib.load(SVM_MODEL_PATH)

    model = artifact["model"]
    scaler = artifact["scaler"]
    features = artifact["features"]

    required = set(features + ["health_label", "bearing_id"])

    if not required.issubset(feature_data.columns):
        pytest.fail("Required deployment feature columns are missing.")

    healthy = feature_data[
        feature_data["health_label"] == 0
    ].head(1)

    damaged = feature_data[
        feature_data["health_label"] == 1
    ].head(1)

    if healthy.empty or damaged.empty:
        pytest.skip("Healthy or damaged feature samples unavailable.")

    sample = pd.concat([healthy, damaged])

    X = sample[features].to_numpy(dtype=float)

    assert np.isfinite(X).all()

    X_scaled = scaler.transform(X)

    scores = -model.decision_function(X_scaled)

    predictions = (
        scores > float(artifact["threshold"])
    ).astype(int)

    assert len(scores) == 2
    assert np.isfinite(scores).all()
    assert set(predictions).issubset({0, 1})
