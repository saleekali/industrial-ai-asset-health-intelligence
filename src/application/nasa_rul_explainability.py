
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.application.nasa_rul_inference import NASA_RULInference


class NASA_RULSHAPExplainer:
    """Explain live NASA FD001 Random Forest RUL predictions."""

    def __init__(
        self,
        inference: NASA_RULInference,
    ) -> None:

        self.inference = inference

        # Load only Random Forest when SHAP is requested.
        self.inference.load_random_forest()

        pipeline = self.inference.random_forest

        if not hasattr(pipeline, "named_steps"):
            raise TypeError(
                "Random Forest artifact must be a sklearn Pipeline."
            )

        required_steps = {
            "imputer",
            "random_forest",
        }

        if not required_steps.issubset(
            pipeline.named_steps
        ):
            raise ValueError(
                "Random Forest pipeline must contain "
                "'imputer' and 'random_forest' steps."
            )

        self.imputer = pipeline.named_steps["imputer"]
        self.forest = pipeline.named_steps["random_forest"]

        self.feature_columns = list(
            inference.rf_feature_columns
        )

        self.explainer = shap.TreeExplainer(
            self.forest,
            feature_perturbation="tree_path_dependent",
        )

    def explain(
        self,
        engine_data: pd.DataFrame,
        top_n: int = 15,
    ) -> dict[str, Any]:

        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise TypeError(
                "top_n must be an integer."
            )

        if not 1 <= top_n <= len(self.feature_columns):
            raise ValueError(
                f"top_n must be between 1 and "
                f"{len(self.feature_columns)}."
            )

        data = self.inference._validate_engine_data(
            engine_data
        )

        features = self.inference._build_tree_features(
            data,
            self.feature_columns,
        )

        transformed = self.imputer.transform(
            features
        )

        shap_values = self.explainer.shap_values(
            transformed,
            check_additivity=True,
        )

        values = np.asarray(
            shap_values,
            dtype=float,
        )

        if values.ndim == 2:
            values = values[0]

        values = values.reshape(-1)

        base_values = np.asarray(
            self.explainer.expected_value,
            dtype=float,
        ).reshape(-1)

        if base_values.size != 1:
            raise ValueError(
                "Unexpected SHAP baseline for regression model."
            )

        base_value = float(base_values[0])

        prediction = float(
            self.forest.predict(transformed)[0]
        )

        reconstructed_prediction = float(
            base_value + values.sum()
        )

        additivity_error = abs(
            prediction - reconstructed_prediction
        )

        if additivity_error > max(
            1e-4,
            abs(prediction) * 1e-5,
        ):
            raise RuntimeError(
                "SHAP additivity check failed. "
                f"Error: {additivity_error:.8f}"
            )

        feature_values = np.asarray(
            transformed,
            dtype=float,
        )[0]

        explanation_table = pd.DataFrame(
            {
                "feature": self.feature_columns,
                "feature_value": feature_values,
                "shap_value": values,
                "absolute_shap": np.abs(values),
            }
        )

        explanation_table = explanation_table.sort_values(
            "absolute_shap",
            ascending=False,
        )

        top_features = explanation_table.head(top_n)

        contributions = [
            {
                "feature": str(row.feature),
                "feature_value": float(row.feature_value),
                "shap_value": float(row.shap_value),
                "impact": (
                    "increases predicted RUL"
                    if row.shap_value > 0
                    else "decreases predicted RUL"
                    if row.shap_value < 0
                    else "no impact"
                ),
            }
            for row in top_features.itertuples(
                index=False
            )
        ]

        return {
            "engine_id": int(
                data["unit_number"].iloc[0]
            ),
            "last_cycle": int(
                data["cycle"].iloc[-1]
            ),
            "model": "random_forest",
            "predicted_rul_cycles": prediction,
            "baseline_rul_cycles": base_value,
            "reconstructed_prediction": reconstructed_prediction,
            "additivity_error": additivity_error,
            "explained_features": len(
                self.feature_columns
            ),
            "top_features": contributions,
            "explanation_method": "SHAP TreeExplainer",
            "feature_perturbation": "tree_path_dependent",
            "interpretation_note": (
                "Positive SHAP values increase the model's "
                "predicted RUL relative to its baseline. "
                "Negative values decrease it. These are model "
                "attributions, not causal explanations."
            ),
        }
