
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.features.rul_features import add_rul_features


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

RF_PATH = MODEL_DIR / "random_forest_fd001.joblib"
XGB_PATH = MODEL_DIR / "xgboost_fd001.joblib"
LSTM_PATH = MODEL_DIR / "lstm_fd001.pth"
LSTM_SCALER_PATH = MODEL_DIR / "lstm_fd001_scaler.joblib"

DEVICE = torch.device("cpu")
LSTM_SEQUENCE_LENGTH = 30

SETTING_COLUMNS = [
    "setting_1",
    "setting_2",
    "setting_3",
]

SENSOR_COLUMNS = [
    f"sensor_{i}" for i in range(1, 22)
]

RAW_FEATURE_COLUMNS = SETTING_COLUMNS + SENSOR_COLUMNS


# ============================================================
# LSTM ARCHITECTURE
# Must match the original training architecture.
# ============================================================

class RUL_LSTM(nn.Module):

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        output, _ = self.lstm(x)

        final_output = output[:, -1, :]

        prediction = self.regressor(final_output)

        return prediction.squeeze(1)


# ============================================================
# NASA RUL INFERENCE
# ============================================================

class NASA_RULInference:

    def __init__(self) -> None:

        self.device = DEVICE

        self.random_forest = None
        self.xgboost = None
        self.lstm = None
        self.lstm_scaler = None

        self.lstm_feature_columns = None
        self.rf_feature_columns = None
        self.xgb_feature_columns = None

        self._load_models()

    # --------------------------------------------------------
    # LOAD TRAINED MODELS
    # --------------------------------------------------------

    def _load_models(self) -> None:

        required_files = [
            RF_PATH,
            XGB_PATH,
            LSTM_PATH,
            LSTM_SCALER_PATH,
        ]

        missing_files = [
            str(path)
            for path in required_files
            if not path.exists()
        ]

        if missing_files:
            raise FileNotFoundError(
                "Missing NASA model artifacts:\n"
                + "\n".join(missing_files)
            )

        print("Loading NASA FD001 models...")

        self.random_forest = joblib.load(RF_PATH)
        self.xgboost = joblib.load(XGB_PATH)

        self.rf_feature_columns = list(
            self.random_forest.feature_names_in_
        )

        self.xgb_feature_columns = list(
            self.xgboost.feature_names_in_
        )

        checkpoint = torch.load(
            LSTM_PATH,
            map_location=self.device,
            weights_only=False,
        )

        self.lstm_scaler = joblib.load(
            LSTM_SCALER_PATH
        )

        self.lstm_feature_columns = list(
            checkpoint["feature_columns"]
        )

        self.lstm = RUL_LSTM(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
            dropout=checkpoint["dropout"],
        )

        self.lstm.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.lstm.to(self.device)
        self.lstm.eval()

        if len(self.rf_feature_columns) != 150:
            raise ValueError(
                "Unexpected Random Forest feature count."
            )

        if len(self.xgb_feature_columns) != 150:
            raise ValueError(
                "Unexpected XGBoost feature count."
            )

        if len(self.lstm_feature_columns) != 20:
            raise ValueError(
                "Unexpected LSTM feature count."
            )

        if self.lstm_scaler.n_features_in_ != 20:
            raise ValueError(
                "LSTM scaler feature count mismatch."
            )

        print("Random Forest loaded: 150 features")
        print("XGBoost loaded: 150 features")
        print("LSTM loaded: 20 features, sequence length 30")
        print("All NASA models loaded successfully.")

    # --------------------------------------------------------
    # VALIDATE INPUT DATA
    # --------------------------------------------------------

    @staticmethod
    def _validate_engine_data(
        engine_data: pd.DataFrame,
    ) -> pd.DataFrame:

        if not isinstance(engine_data, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if engine_data.empty:
            raise ValueError(
                "Engine history is empty."
            )

        required_columns = [
            "unit_number",
            "cycle",
            *RAW_FEATURE_COLUMNS,
        ]

        missing = [
            column
            for column in required_columns
            if column not in engine_data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        data = engine_data[required_columns].copy()

        if data.isna().any().any():
            raise ValueError(
                "Input contains missing values."
            )

        numeric_columns = [
            "unit_number",
            "cycle",
            *RAW_FEATURE_COLUMNS,
        ]

        for column in numeric_columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="raise",
            )

        if not np.isfinite(
            data[numeric_columns].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Input contains non-finite numeric values."
            )

        if (data["unit_number"] <= 0).any():
            raise ValueError(
                "Engine identifiers must be positive."
            )

        if (data["cycle"] <= 0).any():
            raise ValueError(
                "Cycle numbers must be positive."
            )

        if not np.all(
            data["unit_number"].to_numpy()
            == np.floor(data["unit_number"].to_numpy())
        ):
            raise ValueError(
                "Engine identifiers must be integers."
            )

        if not np.all(
            data["cycle"].to_numpy()
            == np.floor(data["cycle"].to_numpy())
        ):
            raise ValueError(
                "Cycle numbers must be integers."
            )

        if data["unit_number"].nunique() != 1:
            raise ValueError(
                "Provide data for exactly one engine."
            )

        if data["cycle"].duplicated().any():
            raise ValueError(
                "Duplicate engine cycles detected."
            )

        data = data.sort_values(
            "cycle"
        ).reset_index(drop=True)

        return data

    # --------------------------------------------------------
    # FEATURE ENGINEERING FOR RANDOM FOREST / XGBOOST
    # --------------------------------------------------------

    def _build_tree_features(
        self,
        engine_data: pd.DataFrame,
        feature_columns: list[str],
    ) -> pd.DataFrame:

        engineered = add_rul_features(
            engine_data.copy(),
            sensor_columns=SENSOR_COLUMNS,
            rolling_windows=(5, 10),
            lag_steps=(1, 2),
        )

        missing = [
            column
            for column in feature_columns
            if column not in engineered.columns
        ]

        if missing:
            raise ValueError(
                "Engineered features do not match the "
                f"trained model schema. Missing: {missing[:10]}"
            )

        latest_features = engineered[
            feature_columns
        ].iloc[[-1]].copy()

        return latest_features

    # --------------------------------------------------------
    # RANDOM FOREST PREDICTION
    # --------------------------------------------------------

    def _predict_random_forest(
        self,
        engine_data: pd.DataFrame,
    ) -> float:

        features = self._build_tree_features(
            engine_data,
            self.rf_feature_columns,
        )

        prediction = self.random_forest.predict(
            features
        )

        return float(prediction[0])

    # --------------------------------------------------------
    # XGBOOST PREDICTION
    # --------------------------------------------------------

    def _predict_xgboost(
        self,
        engine_data: pd.DataFrame,
    ) -> float:

        features = self._build_tree_features(
            engine_data,
            self.xgb_feature_columns,
        )

        prediction = self.xgboost.predict(
            features
        )

        return float(prediction[0])

    # --------------------------------------------------------
    # LSTM PREDICTION
    # --------------------------------------------------------

    def _predict_lstm(
        self,
        engine_data: pd.DataFrame,
    ) -> float:

        if len(engine_data) < LSTM_SEQUENCE_LENGTH:
            raise ValueError(
                "LSTM requires at least 30 engine cycles."
            )

        latest_sequence = engine_data.tail(
            LSTM_SEQUENCE_LENGTH
        ).copy()

        cycles = latest_sequence["cycle"].to_numpy()

        if not np.all(np.diff(cycles) == 1):
            raise ValueError(
                "The latest 30 cycles must be consecutive."
            )

        features = latest_sequence[
            self.lstm_feature_columns
        ].copy()

        scaled_features = self.lstm_scaler.transform(
            features
        )

        tensor = torch.tensor(
            scaled_features,
            dtype=torch.float32,
        ).unsqueeze(0).to(self.device)

        self.lstm.eval()

        with torch.no_grad():

            prediction = self.lstm(
                tensor
            )

        return float(prediction.item())

    # --------------------------------------------------------
    # PUBLIC PREDICTION INTERFACE
    # --------------------------------------------------------

    def predict(
        self,
        engine_data: pd.DataFrame,
        model_name: str = "lstm",
    ) -> dict[str, Any]:

        data = self._validate_engine_data(
            engine_data
        )

        model_name = model_name.lower().strip()

        predictors = {
            "random_forest": self._predict_random_forest,
            "xgboost": self._predict_xgboost,
            "lstm": self._predict_lstm,
        }

        if model_name not in predictors:
            raise ValueError(
                "Unsupported model. Choose: "
                "'random_forest', 'xgboost', or 'lstm'."
            )

        predicted_rul = predictors[model_name](data)

        if not np.isfinite(predicted_rul):
            raise ValueError(
                "Model returned a non-finite prediction."
            )

        return {
            "engine_id": int(data["unit_number"].iloc[0]),
            "last_cycle": int(data["cycle"].iloc[-1]),
            "model": model_name,
            "predicted_rul_cycles": predicted_rul,
        }

    # --------------------------------------------------------
    # RUN ALL THREE MODELS
    # --------------------------------------------------------

    def predict_all(
        self,
        engine_data: pd.DataFrame,
    ) -> dict[str, Any]:

        results = {}

        for model_name in [
            "random_forest",
            "xgboost",
            "lstm",
        ]:

            results[model_name] = self.predict(
                engine_data,
                model_name=model_name,
            )

        return {
            "engine_id": results["lstm"]["engine_id"],
            "last_cycle": results["lstm"]["last_cycle"],
            "predictions": results,
        }
