
import pytest

from src.application.nasa_rul_inference import NASA_RULInference
from src.data.load_nasa import load_fd001


@pytest.fixture(scope="module")
def inference():
    return NASA_RULInference()


@pytest.fixture(scope="module")
def test_data():
    _, test_df, _ = load_fd001()
    return test_df


def test_multiple_engines(inference, test_data):

    engine_ids = [1, 10, 50, 100]

    for engine_id in engine_ids:

        engine = test_data[
            test_data["unit_number"] == engine_id
        ].copy()

        result = inference.predict_all(engine)

        assert result["engine_id"] == engine_id
        assert len(result["predictions"]) == 3

        for prediction in result["predictions"].values():
            assert isinstance(
                prediction["predicted_rul_cycles"],
                float
            )

        print(
            f"Engine {engine_id}: "
            f"{result['predictions']['lstm']['predicted_rul_cycles']:.2f} "
            "LSTM RUL cycles"
        )


def test_reject_duplicate_cycles(inference, test_data):

    engine = test_data[
        test_data["unit_number"] == 1
    ].copy()

    duplicated = engine.iloc[[0]]

    invalid_engine = __import__("pandas").concat(
        [engine, duplicated],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):
        inference.predict(invalid_engine, "lstm")


def test_reject_unknown_model(inference, test_data):

    engine = test_data[
        test_data["unit_number"] == 1
    ].copy()

    with pytest.raises(ValueError, match="Unsupported model"):
        inference.predict(engine, "unknown_model")
