
from functools import lru_cache

from src.industrial_connectivity.ingestion import machine_store


@lru_cache(maxsize=1)
def get_nasa_inference():
    """Load NASA FD001 inference only when requested."""
    from src.application.nasa_rul_inference import NASA_RULInference

    return NASA_RULInference()


@lru_cache(maxsize=1)
def get_nasa_shap_explainer():
    """Load NASA SHAP explainer only when requested."""
    from src.application.nasa_rul_explainability import (
        NASA_RULSHAPExplainer,
    )

    return NASA_RULSHAPExplainer(get_nasa_inference())


@lru_cache(maxsize=1)
def get_paderborn_inference():
    """Load Paderborn anomaly inference only when requested."""
    from src.application.paderborn_anomaly_inference import (
        PaderbornAnomalyInference,
    )

    return PaderbornAnomalyInference()


@lru_cache(maxsize=1)
def get_paderborn_fault_inference():
    """Load Paderborn fault inference only when requested."""
    from src.application.paderborn_fault_inference import (
        PaderbornFaultInference,
    )

    return PaderbornFaultInference()
