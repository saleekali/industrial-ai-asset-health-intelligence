
from src.application.nasa_rul_inference import NASA_RULInference
from src.data.load_nasa import load_fd001


def test_all_nasa_models_predict():

    _, test_df, _ = load_fd001()

    engine_id = test_df["unit_number"].iloc[0]

    engine_data = test_df[
        test_df["unit_number"] == engine_id
    ].copy()

    inference = NASA_RULInference()

    results = inference.predict_all(engine_data)

    print("\nNASA FD001 PREDICTION RESULTS")
    print("=" * 55)
    print(f"Engine ID: {results['engine_id']}")
    print(f"Last observed cycle: {results['last_cycle']}")

    for model_name, result in results["predictions"].items():

        predicted_rul = result["predicted_rul_cycles"]

        print(
            f"{model_name}: "
            f"{predicted_rul:.2f} cycles"
        )

        assert isinstance(predicted_rul, float)

    assert len(results["predictions"]) == 3

    print("\nAll three models generated predictions successfully.")
