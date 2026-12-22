
import requests


API_BASE_URL = "http://127.0.0.1:8000"


# ----------------------------------------
# API HEALTH
# ----------------------------------------

def check_api_health():
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5,
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        return None


# ----------------------------------------
# AVAILABLE MODELS
# ----------------------------------------

def get_available_models():
    try:
        response = requests.get(
            f"{API_BASE_URL}/models",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        return None


# ----------------------------------------
# NASA RUL PREDICTION
# ----------------------------------------

def predict_rul(engine_id, model_name, cycles):
    payload = {
        "engine_id": engine_id,
        "model": model_name,
        "cycles": cycles,
    }

    response = requests.post(
        f"{API_BASE_URL}/predict/rul",
        json=payload,
        timeout=60,
    )

    response.raise_for_status()
    return response.json()


# ----------------------------------------
# NASA LIVE SHAP EXPLAINABILITY
# ----------------------------------------

def explain_rul(engine_id, cycles):
    """
    Request a live SHAP explanation for
    the NASA FD001 Random Forest RUL prediction.
    """

    payload = {
        "engine_id": engine_id,
        "model": "random_forest",
        "cycles": cycles,
    }

    response = requests.post(
        f"{API_BASE_URL}/explain/rul",
        json=payload,
        timeout=120,
    )

    response.raise_for_status()
    return response.json()


# ----------------------------------------
# PADERBORN ANOMALY DETECTION
# ----------------------------------------

def predict_anomaly(file_bytes, filename):
    """
    Submit a Paderborn MATLAB recording
    to the FastAPI anomaly endpoint.
    """

    files = {
        "file": (
            filename,
            file_bytes,
            "application/octet-stream",
        )
    }

    response = requests.post(
        f"{API_BASE_URL}/predict/anomaly",
        files=files,
        timeout=120,
    )

    response.raise_for_status()
    return response.json()


# ----------------------------------------
# PADERBORN FAULT DIAGNOSIS
# ----------------------------------------

def predict_fault(file_bytes, filename):
    """
    Submit a Paderborn MATLAB recording
    to the FastAPI fault diagnosis endpoint.
    """

    files = {
        "file": (
            filename,
            file_bytes,
            "application/octet-stream",
        )
    }

    response = requests.post(
        f"{API_BASE_URL}/predict/fault",
        files=files,
        timeout=120,
    )

    response.raise_for_status()
    return response.json()
