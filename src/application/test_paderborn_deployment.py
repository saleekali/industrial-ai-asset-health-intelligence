from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "deployment" / "paderborn"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"


def main():
    print("=" * 65)
    print("PADERBORN DEPLOYMENT MODEL TEST")
    print("=" * 65)

    anomaly_bundle = joblib.load(MODEL_DIR / "anomaly_svm.joblib")
    fault_bundle = joblib.load(MODEL_DIR / "fault_random_forest.joblib")

    df = pd.read_csv(DATA_PATH)
    sample = df.iloc[[0]]

    print("\n1. ANOMALY DETECTION")

    anomaly_features = anomaly_bundle["features"]
    X_anomaly = sample[anomaly_features].to_numpy(dtype=float)
    X_scaled = anomaly_bundle["scaler"].transform(X_anomaly)

    anomaly_score = float(
        -anomaly_bundle["model"].decision_function(X_scaled)[0]
    )
    anomaly_prediction = anomaly_score > 0

    print("Features:", len(anomaly_features))
    print("Anomaly score:", anomaly_score)
    print("Prediction:", "ANOMALY" if anomaly_prediction else "NORMAL")

    print("\n2. FAULT DIAGNOSIS")

    fault_features = fault_bundle["features"]
    fault_model = fault_bundle["model"]

    X_fault = sample[fault_features].astype(float)
    probabilities = fault_model.predict_proba(X_fault)[0]
    predicted_class = int(fault_model.predict(X_fault)[0])

    class_names = fault_bundle["class_names"]

    print("Features:", len(fault_features))
    print("Predicted class:", class_names[predicted_class])
    print("Class probabilities:")

    for class_id, probability in zip(fault_model.classes_, probabilities):
        print(f"  {class_names[int(class_id)]}: {probability:.4f}")

    assert len(anomaly_features) == 8
    assert len(fault_features) == 29
    assert np.isfinite(anomaly_score)
    assert np.isfinite(probabilities).all()
    assert np.isclose(probabilities.sum(), 1.0)

    print("\n" + "=" * 65)
    print("ALL DEPLOYMENT SMOKE TESTS PASSED")
    print("=" * 65)
    print("Note: This is a training-sample inference test, not independent validation.")


if __name__ == "__main__":
    main()
