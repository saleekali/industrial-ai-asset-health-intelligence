
from src.application.nasa_rul_inference import NASA_RULInference


def test_nasa_models_start_unloaded():
    inference = NASA_RULInference()

    assert inference.random_forest is None
    assert inference.xgboost is None
    assert inference.lstm is None


def test_random_forest_loads_on_demand():
    inference = NASA_RULInference()

    inference.load_random_forest()

    assert inference.random_forest is not None
    assert len(inference.rf_feature_columns) == 150


def test_xgboost_loads_on_demand():
    inference = NASA_RULInference()

    inference.load_xgboost()

    assert inference.xgboost is not None
    assert len(inference.xgb_feature_columns) == 150


def test_lstm_loads_on_demand():
    inference = NASA_RULInference()

    inference.load_lstm()

    assert inference.lstm is not None
    assert len(inference.lstm_feature_columns) == 20
