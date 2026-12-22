
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "paderborn_anomaly_svm.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paderborn_all_features.csv"
)


def main():
    print("PADERBORN DEPLOYMENT MODEL TEST")
    print("=" * 55)

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    scaler = artifact["scaler"]
    features = artifact["features"]

    print("Model loaded successfully")
    print("Selected nu:", artifact["selected_nu"])
    print("Features:", features)

    df = pd.read_csv(DATA_PATH)

    # Select one healthy and one damaged bearing.
    healthy = df[df["health_label"] == 0].iloc[[0]]
    damaged = df[df["health_label"] == 1].iloc[[0]]

    sample = pd.concat([healthy, damaged])

    X = sample[features].to_numpy(dtype=float)
    X_scaled = scaler.transform(X)

    scores = -model.decision_function(X_scaled)
    predictions = (scores > artifact["threshold"]).astype(int)

    for index, (_, row) in enumerate(sample.iterrows()):
        print()
        print("Bearing:", row["bearing_id"])
        print("Actual label:", int(row["health_label"]))
        print("Anomaly score:", float(scores[index]))
        print("Predicted label:", int(predictions[index]))

    assert np.isfinite(scores).all()
    assert len(scores) == 2

    print()
    print("ALL DEPLOYMENT MODEL CHECKS PASSED")


if __name__ == "__main__":
    main()
