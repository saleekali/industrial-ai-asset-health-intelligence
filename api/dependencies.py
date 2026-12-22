from src.industrial_connectivity.ingestion import machine_store
from functools import lru_cache

from src.application.nasa_rul_inference import NASA_RULInference
from src.application.nasa_rul_explainability import NASA_RULSHAPExplainer

from src.application.paderborn_anomaly_inference import (
    PaderbornAnomalyInference,
)

from src.application.paderborn_fault_inference import (
    PaderbornFaultInference,
)


@lru_cache(maxsize=1)
def get_nasa_inference() -> NASA_RULInference:
    """Load and cache NASA FD001 inference."""
    return NASA_RULInference()


@lru_cache(maxsize=1)
def get_nasa_shap_explainer() -> NASA_RULSHAPExplainer:
    """Load and cache NASA RUL SHAP explainer."""
    return NASA_RULSHAPExplainer(
        get_nasa_inference()
    )


@lru_cache(maxsize=1)
def get_paderborn_inference() -> PaderbornAnomalyInference:
    """Load and cache Paderborn anomaly inference."""
    return PaderbornAnomalyInference()


@lru_cache(maxsize=1)
def get_paderborn_fault_inference() -> PaderbornFaultInference:
    """Load and cache Paderborn fault diagnosis inference."""
    return PaderbornFaultInference()
