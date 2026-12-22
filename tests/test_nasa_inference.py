
from src.application.nasa_rul_inference import NASA_RULInference


def test_nasa_models_load_successfully():
    inference = NASA_RULInference()

    assert inference.random_forest is not None
    assert inference.xgboost is not None
    assert inference.lstm is not None
    assert inference.lstm_scaler is not None

    assert len(inference.rf_feature_columns) == 150
    assert len(inference.xgb_feature_columns) == 150
    assert len(inference.lstm_feature_columns) == 20

    print("\nNASA FD001 inference models loaded successfully.")
