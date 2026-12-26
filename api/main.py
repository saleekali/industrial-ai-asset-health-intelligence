
import os
import socket
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Query,
)

from api.dependencies import (
    get_nasa_inference,
    get_nasa_shap_explainer,
    get_paderborn_inference,
    get_paderborn_fault_inference,
    machine_store,
)

from api.schemas import (
    ModelsResponse,
    ModelInfo,
    RULPredictionRequest,
    RULPredictionResponse,
    RULPredictionResult,
    RULSHAPExplanationResponse,
    RULSHAPExplanationResult,
    RULSHAPFeatureContribution,
    AnomalyPredictionResponse,
    AnomalyPredictionResult,
    FaultPredictionResponse,
    FaultPredictionResult,
)

from src.industrial_connectivity.schemas import (
    MachineSensorData,
    MachineDataResponse,
)

from src.industrial_connectivity.mqtt_client import (
    start_mqtt_subscriber,
    stop_mqtt_subscriber,
)


PROJECT_NAME = "Industrial AI - Asset Health Intelligence"
API_VERSION = "1.0.0"

MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize database and connectivity services.

    AI models are loaded only when their prediction endpoints
    are requested. This reduces application startup memory.
    """

    try:
        # Initialize persistent TimescaleDB storage
        machine_store.initialize()
        print("TimescaleDB initialized successfully.")

        # Start MQTT subscriber if enabled
        mqtt_enabled = (
            os.getenv("MQTT_ENABLED", "true").lower() == "true"
        )

        if mqtt_enabled:
            start_mqtt_subscriber()
            print("MQTT subscriber startup requested.")
        else:
            print("MQTT subscriber is disabled.")

        print("AI models will be loaded on demand.")

    except Exception as exc:
        print(f"Application initialization failed: {exc}")
        raise

    try:
        yield

    finally:
        stop_mqtt_subscriber()
        print("Application connectivity services stopped.")


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title=PROJECT_NAME,
    description=(
        "Explainable AI-based predictive maintenance "
        "and asset health intelligence platform."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


# ============================================================
# SYSTEM HEALTH CHECK
# ============================================================

@app.get(
    "/health",
    tags=["System"],
)
def health_check():
    """
    Check database and connectivity services.

    AI models are intentionally not loaded during startup.
    """

    checks = {}

    # --------------------------------------------------------
    # 1. DATABASE HEALTH
    # --------------------------------------------------------

    try:
        machine_store.get_machine_ids()

        checks["database"] = {
            "status": "connected",
            "message": "Database query successful.",
        }

    except Exception as exc:
        print(f"Database health check failed: {exc}")

        checks["database"] = {
            "status": "unavailable",
            "message": "Database query failed.",
        }

    # --------------------------------------------------------
    # 2. MQTT BROKER REACHABILITY
    # --------------------------------------------------------

    mqtt_enabled = (
        os.getenv("MQTT_ENABLED", "true").lower() == "true"
    )

    if not mqtt_enabled:

        checks["mqtt_broker"] = {
            "status": "disabled",
            "message": "MQTT integration is disabled.",
        }

    else:

        mqtt_host = os.getenv("MQTT_HOST", "127.0.0.1")

        try:
            mqtt_port = int(os.getenv("MQTT_PORT", "1883"))

            with socket.create_connection(
                (mqtt_host, mqtt_port),
                timeout=2,
            ):
                checks["mqtt_broker"] = {
                    "status": "reachable",
                    "message": (
                        "MQTT broker accepts TCP connections."
                    ),
                }

        except (OSError, ValueError) as exc:
            print(f"MQTT broker health check failed: {exc}")

            checks["mqtt_broker"] = {
                "status": "unavailable",
                "message": "MQTT broker cannot be reached.",
            }

    # --------------------------------------------------------
    # 3. AI MODEL STATUS
    # --------------------------------------------------------

    checks["ai_models"] = {
        "status": "not_loaded",
        "message": (
            "AI models are loaded on demand when prediction "
            "endpoints are called."
        ),
    }

    # --------------------------------------------------------
    # 4. OVERALL SYSTEM STATUS
    # --------------------------------------------------------

    database_ok = (
        checks["database"]["status"] == "connected"
    )

    mqtt_ok = checks["mqtt_broker"]["status"] in [
        "reachable",
        "disabled",
    ]

    overall_status = (
        "healthy"
        if database_ok and mqtt_ok
        else "degraded"
    )

    return {
        "status": overall_status,
        "project": PROJECT_NAME,
        "version": API_VERSION,
        "checks": checks,
    }


# ============================================================
# AVAILABLE MODELS
# ============================================================

@app.get(
    "/models",
    response_model=ModelsResponse,
    tags=["Models"],
)
def list_models():

    return ModelsResponse(
        models=[
            ModelInfo(
                name="Random Forest",
                task="Remaining Useful Life Prediction",
                dataset="NASA C-MAPSS FD001",
                available=True,
            ),
            ModelInfo(
                name="XGBoost",
                task="Remaining Useful Life Prediction",
                dataset="NASA C-MAPSS FD001",
                available=True,
            ),
            ModelInfo(
                name="LSTM",
                task="Remaining Useful Life Prediction",
                dataset="NASA C-MAPSS FD001",
                available=True,
            ),
            ModelInfo(
                name="One-Class SVM",
                task="Bearing Anomaly Detection",
                dataset="Paderborn University Bearing Dataset",
                available=True,
            ),
            ModelInfo(
                name="Random Forest",
                task="Bearing Fault Diagnosis",
                dataset="Paderborn University Bearing Dataset",
                available=True,
            ),
        ]
    )


# ============================================================
# NASA RUL PREDICTION
# ============================================================

@app.post(
    "/predict/rul",
    response_model=RULPredictionResponse,
    tags=["Predictions"],
)
def predict_rul(request: RULPredictionRequest):

    # Load NASA model only when this endpoint is requested.
    try:
        inference = get_nasa_inference()

    except Exception as exc:
        print(f"NASA inference initialization failed: {exc}")

        raise HTTPException(
            status_code=503,
            detail="NASA inference engine is currently unavailable.",
        ) from exc

    records = []

    for cycle in request.cycles:
        record = cycle.model_dump()
        record["unit_number"] = request.engine_id
        records.append(record)

    engine_data = pd.DataFrame(records)

    try:
        result = inference.predict(
            engine_data=engine_data,
            model_name=request.model,
        )

        return RULPredictionResponse(
            status="success",
            dataset="NASA C-MAPSS FD001",
            prediction=RULPredictionResult(**result),
        )

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(f"NASA RUL prediction failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc


# ============================================================
# NASA RUL SHAP EXPLAINABILITY
# ============================================================

@app.post(
    "/explain/rul",
    response_model=RULSHAPExplanationResponse,
    tags=["Explainability"],
)
def explain_rul(request: RULPredictionRequest):

    # Load SHAP explainer only when requested.
    try:
        explainer = get_nasa_shap_explainer()

    except Exception as exc:
        print(f"NASA SHAP initialization failed: {exc}")

        raise HTTPException(
            status_code=503,
            detail="NASA SHAP explainer is currently unavailable.",
        ) from exc

    records = []

    for cycle in request.cycles:
        record = cycle.model_dump()
        record["unit_number"] = request.engine_id
        records.append(record)

    engine_data = pd.DataFrame(records)

    try:
        result = explainer.explain(
            engine_data=engine_data,
            top_n=10,
        )

        impact_mapping = {
            "increases predicted RUL": "increases_predicted_rul",
            "decreases predicted RUL": "decreases_predicted_rul",
            "no impact": "no_impact",
        }

        contributions = []

        for item in result["top_features"]:

            impact = impact_mapping.get(item["impact"])

            if impact is None:
                raise ValueError(
                    f"Unexpected SHAP impact value: {item['impact']}"
                )

            contributions.append(
                RULSHAPFeatureContribution(
                    feature=item["feature"],
                    feature_value=item["feature_value"],
                    shap_value=item["shap_value"],
                    impact=impact,
                )
            )

        explanation = RULSHAPExplanationResult(
            engine_id=result["engine_id"],
            last_cycle=result["last_cycle"],
            model=result["model"],
            predicted_rul_cycles=result["predicted_rul_cycles"],
            baseline_rul_cycles=result["baseline_rul_cycles"],
            reconstructed_prediction_cycles=result[
                "reconstructed_prediction"
            ],
            additivity_error=result["additivity_error"],
            feature_count=result["explained_features"],
            top_features=contributions,
            note=result["interpretation_note"],
        )

        return RULSHAPExplanationResponse(
            status="success",
            dataset="NASA C-MAPSS FD001",
            explanation=explanation,
        )

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(f"NASA RUL SHAP explanation failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="SHAP explanation failed due to an internal error.",
        ) from exc


# ============================================================
# PADERBORN BEARING ANOMALY DETECTION
# ============================================================

@app.post(
    "/predict/anomaly",
    response_model=AnomalyPredictionResponse,
    tags=["Predictions"],
)
async def predict_anomaly(
    file: UploadFile = File(...),
):

    # Load anomaly model only when requested.
    try:
        inference = get_paderborn_inference()

    except Exception as exc:
        print(f"Paderborn anomaly initialization failed: {exc}")

        raise HTTPException(
            status_code=503,
            detail=(
                "Paderborn anomaly inference is currently unavailable."
            ),
        ) from exc

    filename = Path(file.filename or "").name

    if not filename:
        raise HTTPException(
            status_code=422,
            detail="A filename is required.",
        )

    if Path(filename).suffix.lower() != ".mat":
        raise HTTPException(
            status_code=415,
            detail="Only MATLAB .mat recordings are supported.",
        )

    try:
        total_size = 0

        with tempfile.TemporaryDirectory() as temp_dir:

            temporary_path = Path(temp_dir) / filename

            with temporary_path.open("wb") as output_file:

                while True:
                    chunk = await file.read(1024 * 1024)

                    if not chunk:
                        break

                    total_size += len(chunk)

                    if total_size > MAX_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded file exceeds the 100 MB limit.",
                        )

                    output_file.write(chunk)

            if total_size == 0:
                raise HTTPException(
                    status_code=422,
                    detail="Uploaded file is empty.",
                )

            result = inference.predict_from_file(
                file_path=temporary_path,
            )

        return AnomalyPredictionResponse(
            status="success",
            dataset="Paderborn University Bearing Dataset",
            prediction=AnomalyPredictionResult(**result),
        )

    except HTTPException:
        raise

    except (ValueError, TypeError, OSError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(f"Paderborn anomaly prediction failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Anomaly prediction failed due to an internal error.",
        ) from exc

    finally:
        await file.close()


# ============================================================
# PADERBORN BEARING FAULT DIAGNOSIS
# ============================================================

@app.post(
    "/predict/fault",
    response_model=FaultPredictionResponse,
    tags=["Predictions"],
)
async def predict_fault(
    file: UploadFile = File(...),
):

    # Load fault diagnosis model only when requested.
    try:
        inference = get_paderborn_fault_inference()

    except Exception as exc:
        print(f"Paderborn fault initialization failed: {exc}")

        raise HTTPException(
            status_code=503,
            detail=(
                "Paderborn fault inference is currently unavailable."
            ),
        ) from exc

    filename = Path(file.filename or "").name

    if not filename:
        raise HTTPException(
            status_code=422,
            detail="A filename is required.",
        )

    if Path(filename).suffix.lower() != ".mat":
        raise HTTPException(
            status_code=415,
            detail="Only MATLAB .mat recordings are supported.",
        )

    try:
        total_size = 0

        with tempfile.TemporaryDirectory() as temp_dir:

            # Preserve the original filename because the
            # MATLAB internal variable name depends on its stem.
            temporary_path = Path(temp_dir) / filename

            with temporary_path.open("wb") as output_file:

                while True:
                    chunk = await file.read(1024 * 1024)

                    if not chunk:
                        break

                    total_size += len(chunk)

                    if total_size > MAX_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded file exceeds the 100 MB limit.",
                        )

                    output_file.write(chunk)

            if total_size == 0:
                raise HTTPException(
                    status_code=422,
                    detail="Uploaded file is empty.",
                )

            result = inference.predict_from_file(
                file_path=temporary_path,
            )

        return FaultPredictionResponse(
            status="success",
            dataset="Paderborn University Bearing Dataset",
            prediction=FaultPredictionResult(**result),
        )

    except HTTPException:
        raise

    except (ValueError, TypeError, OSError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(f"Paderborn fault prediction failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Fault diagnosis failed due to an internal error.",
        ) from exc

    finally:
        await file.close()


# ============================================================
# INDUSTRIAL MACHINE DATA INGESTION
# ============================================================

@app.post(
    "/industrial/machines/readings",
    response_model=MachineDataResponse,
    tags=["Industrial Connectivity"],
)
def receive_machine_reading(reading: MachineSensorData):

    try:
        return machine_store.add_reading(reading)

    except Exception as exc:
        print(f"Machine data ingestion failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Failed to store machine reading.",
        ) from exc


# ============================================================
# INDUSTRIAL MACHINE LIST
# ============================================================

@app.get(
    "/industrial/machines",
    tags=["Industrial Connectivity"],
)
def list_industrial_machines():

    try:
        machine_ids = machine_store.get_machine_ids()

        return {
            "status": "success",
            "total_machines": len(machine_ids),
            "machines": machine_ids,
        }

    except Exception as exc:
        print(f"Machine list retrieval failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve industrial machines.",
        ) from exc


# ============================================================
# INDUSTRIAL MACHINE READINGS
# ============================================================

@app.get(
    "/industrial/machines/{machine_id}/readings",
    tags=["Industrial Connectivity"],
)
def get_machine_readings(
    machine_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
):

    try:
        readings = machine_store.get_readings(
            machine_id=machine_id,
            limit=limit,
        )

        return {
            "status": "success",
            "machine_id": machine_id,
            "total_readings": len(readings),
            "readings": readings,
        }

    except Exception as exc:
        print(f"Machine readings retrieval failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve industrial machine readings.",
        ) from exc


# ============================================================
# LATEST MACHINE READING
# ============================================================

@app.get(
    "/industrial/machines/{machine_id}/latest",
    tags=["Industrial Connectivity"],
)
def get_latest_machine_reading(machine_id: str):

    try:
        reading = machine_store.get_latest_reading(machine_id)

        if reading is None:
            raise HTTPException(
                status_code=404,
                detail=f"No readings found for machine '{machine_id}'.",
            )

        return {
            "status": "success",
            "machine_id": machine_id,
            "latest_reading": reading,
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(f"Latest machine reading retrieval failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve the latest machine reading.",
        ) from exc
