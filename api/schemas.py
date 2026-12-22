
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal


class HealthResponse(BaseModel):
    status: str
    project: str
    version: str


class ModelInfo(BaseModel):
    name: str
    task: str
    dataset: str
    available: bool


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


# -------------------------------
# NASA RUL schemas
# -------------------------------

class EngineCycle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cycle: int = Field(gt=0)

    setting_1: float
    setting_2: float
    setting_3: float

    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float


class RULPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_id: int = Field(gt=0)
    model: Literal["random_forest", "xgboost", "lstm"] = "lstm"
    cycles: list[EngineCycle] = Field(min_length=1)


class RULPredictionResult(BaseModel):
    engine_id: int
    last_cycle: int
    model: str
    predicted_rul_cycles: float


class RULPredictionResponse(BaseModel):
    status: str
    dataset: str
    prediction: RULPredictionResult


# -------------------------------
# NASA SHAP explainability schemas
# -------------------------------

class RULSHAPFeatureContribution(BaseModel):
    feature: str
    feature_value: float
    shap_value: float
    impact: Literal[
        "increases_predicted_rul",
        "decreases_predicted_rul",
        "no_impact",
    ]


class RULSHAPExplanationResult(BaseModel):
    engine_id: int
    last_cycle: int
    model: str
    predicted_rul_cycles: float
    baseline_rul_cycles: float
    reconstructed_prediction_cycles: float
    additivity_error: float
    feature_count: int
    top_features: list[RULSHAPFeatureContribution]
    note: str


class RULSHAPExplanationResponse(BaseModel):
    status: str
    dataset: str
    explanation: RULSHAPExplanationResult


# -------------------------------
# Paderborn anomaly schemas
# -------------------------------

class AnomalyPredictionResult(BaseModel):
    bearing_id: str | None
    recording_name: str
    model: str
    anomaly_score: float
    threshold: float
    predicted_label: int
    classification: Literal["HEALTHY", "ANOMALY"]
    sampling_rate_hz: float
    sample_count: int
    features_used: list[str]


class AnomalyPredictionResponse(BaseModel):
    status: str
    dataset: str
    prediction: AnomalyPredictionResult


# -------------------------------
# Paderborn fault diagnosis schemas
# -------------------------------

class FaultPredictionResult(BaseModel):
    bearing_id: str | None
    recording_name: str
    model: str
    predicted_label: int
    predicted_class: str
    classification: str
    confidence: float
    class_probabilities: dict[str, float]
    sampling_rate_hz: float
    sample_count: int
    features_used: list[str]


class FaultPredictionResponse(BaseModel):
    status: str
    dataset: str
    prediction: FaultPredictionResult
