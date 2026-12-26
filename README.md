# Industrial AI – Asset Health Intelligence

### Explainable AI-Based Predictive Maintenance Using Machine Learning and Deep Learning

An integrated predictive maintenance platform combining Remaining Useful Life (RUL) estimation, bearing anomaly detection, fault diagnosis, explainable AI and industrial IoT data connectivity.

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js-black)](https://nextjs.org/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-61%20Passed-success)](#testing)
[![License](https://img.shields.io/badge/License-See%20Dataset%20Terms-lightgrey)](#datasets-and-attribution)

**Repository:** https://github.com/saleekali/industrial-ai-asset-health-intelligence

---

## 1. Project Overview

Industrial AI – Asset Health Intelligence is a machine learning and deep learning platform developed to investigate and demonstrate predictive maintenance techniques for industrial equipment.

The system analyses equipment sensor measurements and vibration signals to support three main tasks:

- **Remaining Useful Life Prediction:** Estimating the remaining useful life of turbofan engines using NASA C-MAPSS FD001.
- **Bearing Anomaly Detection:** Identifying abnormal bearing behaviour using vibration-derived features from the Paderborn University Bearing Dataset.
- **Bearing Fault Diagnosis:** Classifying bearing fault conditions using machine learning models.

The platform also integrates SHAP-based model explainability, a FastAPI inference backend, interactive dashboards, persistent industrial sensor data storage and simulated MQTT and OPC UA connectivity.

The two research datasets represent different equipment systems and are processed through separate modelling pipelines.

## Application Screenshots

Explore the main interfaces of the Industrial AI – Asset Health Intelligence platform.

### Fleet Command Centre
![Main Dashboard](reports/screenshots/main-dashboard.png)

### Predictive Maintenance – RUL Prediction
![Predictive Maintenance](reports/screenshots/predictive-maintenance.png)

### Bearing Fault and Anomaly Diagnostics
![Diagnostics](reports/screenshots/diagnostics-page.png)

### Live Industrial Machine Monitoring
![Industrial Monitoring](reports/screenshots/industrial-monitoring.png)

## 2. Key Features

### Predictive Maintenance
- LSTM-based Remaining Useful Life prediction.
- Random Forest and XGBoost regression baselines.
- Engine degradation and sensor trend analysis.
- Model comparison using MAE, RMSE and NASA scoring.

### Bearing Health Intelligence
- Vibration signal processing.
- Statistical and frequency-domain feature extraction.
- Bearing anomaly detection using One-Class SVM.
- Bearing fault classification using Random Forest.
- Comparative investigation of Random Forest, XGBoost and 1D CNN.

### Explainable AI
- SHAP global feature importance.
- Local prediction explanations.
- Feature contribution analysis.
- Interpretation of sensor-related model behaviour.

### Industrial Connectivity
- MQTT-based sensor data publishing and ingestion.
- OPC UA client integration with a simulated server.
- FastAPI sensor ingestion endpoints.
- TimescaleDB-backed persistent storage.
- Industrial machine monitoring and historical readings.

### Web Application
- Interactive Next.js dashboard.
- Predictive maintenance interface.
- Diagnostics and monitoring pages.
- FastAPI backend integration.
- Visualisation of machine health and sensor readings.

## 3. System Architecture

The project uses separate research pipelines for NASA C-MAPSS and Paderborn bearing data. Their results are integrated through a common application layer.

```text
              RESEARCH DATASETS
                      |
          +-----------+-----------+
          |                       |
          v                       v
    NASA C-MAPSS             Paderborn Bearing
       FD001                     Dataset
          |                       |
          v                       v
   Data Processing          Signal Processing
   Feature Engineering      Feature Extraction
          |                       |
          v                       v
   RUL Prediction           Anomaly Detection
   RF / XGBoost / LSTM      One-Class SVM
          |                       |
          |                  Fault Diagnosis
          |                  Random Forest
          |                       |
          +-----------+-----------+
                      |
                      v
              Model Evaluation
                      |
                      v
              Explainable AI
                   SHAP
                      |
                      v
                FastAPI Backend
                      |
          +-----------+-----------+
          |                       |
          v                       v
   Next.js Frontend          Industrial Data
   Web Dashboard             Ingestion API
                                  |
                      +-----------+-----------+
                      |           |           |
                      v           v           v
                  MQTT Broker  OPC UA    Sensor Simulator
                      |         Client
                      +-----------+-----------+
                                  |
                                  v
                              TimescaleDB
```

### Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Signal Processing | SciPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Explainable AI | SHAP |
| Backend | FastAPI |
| Frontend | Next.js, React, TypeScript |
| UI Styling | Tailwind CSS |
| Visualisation | Recharts |
| Database | PostgreSQL, TimescaleDB |
| Messaging | MQTT, Mosquitto |
| Industrial Communication | OPC UA, asyncua |
| Testing | Pytest |
| Infrastructure | Docker Compose |
| Version Control | Git, GitHub |

## 4. Research Datasets

### 4.1 NASA C-MAPSS FD001

**Purpose:** Turbofan engine degradation modelling and Remaining Useful Life estimation.

The FD001 subset contains simulated turbofan engine run-to-failure trajectories and multivariate sensor measurements.

Dataset characteristics:

- Training trajectories: 20,631 rows.
- Test trajectories: 13,096 rows.
- Training engines: 100.
- Test engines: 100.
- RUL ground-truth values: 100.
- Operating conditions: 1.
- Fault modes: 1.

Models developed:
- Random Forest Regressor.
- XGBoost Regressor.
- LSTM neural network.

The LSTM model uses sequential sensor data and was evaluated against the traditional machine learning baselines.

### 4.2 Paderborn University Bearing Dataset

**Purpose:** Bearing condition monitoring, anomaly detection and fault diagnosis.

The project processes vibration recordings from the Paderborn University Bearing Data Center.

Dataset processing summary:

- 32 independent bearings.
- 2,560 recordings identified.
- 2,559 successfully parsed recordings.
- 1 unusual MAT-file parsing issue documented.
- 29 extracted features.
- Four operating conditions.

The processed feature dataset contains 2,559 recordings and 39 columns, including metadata and extracted features.

The project evaluates bearing-level performance using bearing-aware cross-validation to avoid treating recordings from the same bearing as independent test subjects.

### Dataset Sources

- [NASA C-MAPSS Turbofan Engine Degradation Dataset](https://data.nasa.gov/)
- [Paderborn University Bearing Data Center](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)

Dataset attribution and applicable licence conditions must be respected. NASA C-MAPSS is a simulated degradation benchmark, and the Paderborn dataset represents laboratory bearing measurements.

## 5. Experimental Results

### 5.1 NASA C-MAPSS FD001 – RUL Prediction

Held-out test results:

| Model | MAE | RMSE | Mean NASA Score |
|---|---:|---:|---:|
| Random Forest | 23.1138 | 33.4616 | 2,282.4702 |
| XGBoost | 25.5218 | 35.5235 | 1,445.4928 |
| LSTM | **18.1466** | **25.4420** | **408.0481** |

**Main finding:** The LSTM achieved the strongest performance among the evaluated models on the held-out FD001 test set.

The NASA scoring function penalises late RUL predictions more heavily than early predictions. Lower scores indicate better performance.

### 5.2 Paderborn – Bearing Anomaly Detection

The selected One-Class SVM anomaly detection approach was evaluated using nested bearing-level cross-validation.

| Metric | Result |
|---|---:|
| Accuracy | 90.63% |
| Balanced Accuracy | 87.82% |
| Precision | 96.00% |
| Recall | 92.31% |
| F1-score | 94.12% |
| ROC-AUC | 96.79% |

Confusion matrix:

| | Predicted Healthy | Predicted Damaged |
|---|---:|---:|
| Actual Healthy | 5 | 1 |
| Actual Damaged | 2 | 24 |

These results represent internal cross-validation performance, not independent external validation.

### 5.3 Paderborn – Fault Diagnosis

The bearing-level three-fold cross-validation comparison produced the following results:

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Random Forest | 62.50% | 59.28% | 61.90% |
| XGBoost | 53.13% | — | — |
| 1D CNN | 53.13% | 50.76% | 50.91% |

The Random Forest achieved the strongest accuracy among these evaluated models. However, the results also show that fault classification remains challenging, particularly for underrepresented fault classes.

The combined-fault class contains very few independent bearings, limiting the strength of conclusions for that class.

## 6. Explainable AI

SHAP was used to investigate the influence of engineered sensor features on the Random Forest RUL model.

The leading features in the global analysis included:

- Sensor 4 rolling mean over 10 cycles.
- Sensor 21 rolling mean over 10 cycles.
- Sensor 4 rolling mean over 5 cycles.
- Sensor 9 rolling mean over 10 cycles.
- Sensor 11 rolling mean over 5 cycles.

The project includes global feature importance and local prediction explanations.

SHAP values explain model behaviour and feature contributions. They should not be interpreted as proof of physical causation.

## 7. Backend API

The FastAPI application exposes prediction, explainability and industrial data endpoints.

Base URL during local development:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### Main Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application health checks |
| GET | `/models` | Available model information |
| POST | `/predict/rul` | RUL prediction |
| POST | `/explain/rul` | RUL model explanation |
| POST | `/predict/anomaly` | Bearing anomaly prediction |
| POST | `/predict/fault` | Bearing fault classification |
| POST | `/industrial/machines/readings` | Ingest machine readings |
| GET | `/industrial/machines` | List monitored machines |
| GET | `/industrial/machines/{machine_id}/readings` | Retrieve historical readings |
| GET | `/industrial/machines/{machine_id}/latest` | Retrieve latest reading |

## 8. Industrial IoT Connectivity

The platform includes a simulated industrial connectivity workflow.

### MQTT

Mosquitto is used as the MQTT broker for sensor message publishing and ingestion.

Example topic:

`industrial/{machine_id}/readings`

The MQTT publishing and subscriber-to-database workflow was tested, including retrieval of ingested readings through the API.

### OPC UA

The project includes an OPC UA client and a simulated OPC UA server.

The client reads simulated machine parameters, including:

- Vibration RMS.
- Temperature.
- Pressure.
- Motor current.
- Rotational speed.
- Operating status.

The OPC UA integration was tested against the local simulated server. It has not been validated against a physical PLC or production machine.

### Database

TimescaleDB provides persistent storage for industrial machine readings.

The database is used to retrieve machine histories and latest readings through the API.

**Important:** Simulated sensor values and example operating thresholds are demonstration data, not validated industrial safety limits.

## 9. Repository Structure

```text
Industrial-AI-Asset-Health-Intelligence/
│
├── api/                       # FastAPI backend
├── dashboard/                 # Streamlit dashboard
├── frontend/                  # Next.js frontend
│   └── src/app/
│
├── data/
│   └── processed/             # Processed research data
│
├── deployment/
│   └── mosquitto/             # MQTT broker configuration
│
├── docs/
│   ├── datasets/
│   └── research/
│
├── experiments/               # Evaluation outputs and analysis
│
├── models/                    # Trained model artifacts
│
├── reports/
│   ├── figures/
│   ├── research/
│   └── tables/
│
├── scripts/                   # Utility scripts
├── src/
│   ├── anomaly_detection/
│   ├── application/
│   ├── data/
│   ├── explainability/
│   ├── fault_diagnosis/
│   ├── features/
│   ├── industrial_connectivity/
│   ├── preprocessing/
│   └── rul_prediction/
│
├── tests/                     # Automated tests
├── test-results/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Raw research datasets and the large Random Forest model artifact are excluded from the Git repository. The processed datasets and selected deployment artifacts are included.

## 10. Installation and Local Setup

### Prerequisites

- Python 3.13.
- Node.js and npm.
- Docker Desktop with Docker Compose.
- Git.

### Step 1 – Clone the repository

```powershell
git clone https://github.com/saleekali/industrial-ai-asset-health-intelligence.git

cd industrial-ai-asset-health-intelligence
```

### Step 2 – Set up Python

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 3 – Configure environment variables

Create a local `.env` file in the project root.

Configure the database, MQTT and OPC UA settings according to your local environment.

Do not commit the `.env` file or expose passwords and credentials.

### Step 4 – Start infrastructure services

```powershell
docker compose up -d
```

This starts the configured database and MQTT services.

### Step 5 – Start the backend

In the project root with the virtual environment activated:

```powershell
python -m uvicorn api.main:app --reload
```

The API should be available at:

`http://127.0.0.1:8000`

### Step 6 – Start the Next.js frontend

Open another terminal:

```powershell
cd frontend

npm install

npm run dev
```

Open:

`http://localhost:3000`

### Optional – Start the Streamlit dashboard

From the project root, in a separate terminal:

```powershell
streamlit run dashboard/app.py
```

The Streamlit dashboard is an additional interface; the Next.js application is the main web frontend.

## 11. Testing

The project uses Pytest for automated testing.

Run the test suite from the project root:

```powershell
python -m pytest -v
```

**Recorded test result:** 61 tests passed.

The frontend production build was also completed successfully using:

```powershell
npm run build
```

The recorded build completed compilation, TypeScript checks and static page generation successfully.

## 12. Research Limitations

The project has several important limitations:

1. NASA C-MAPSS FD001 is a simulated turbofan engine degradation benchmark and does not establish performance on real commercial aircraft.
2. The Paderborn dataset contains a limited number of independent bearings.
3. Fault diagnosis performance is affected by limited representation of some fault classes.
4. Cross-validation results are internal evaluation results and do not establish external industrial generalisation.
5. The OPC UA integration uses a simulated server rather than a physical industrial controller.
6. MQTT and sensor simulator readings demonstrate data ingestion and storage, not real factory deployment.
7. SHAP explanations describe model contributions rather than physical causality.
8. Uncertainty estimates and calibration experiments have limitations and should not be interpreted as guaranteed prediction intervals.

The platform is a research and demonstration system, not a certified industrial safety or maintenance decision system.

## 13. Future Improvements

Potential future development includes:

- Validation with real industrial sensor data.
- Evaluation across additional NASA C-MAPSS operating conditions.
- More independent bearing samples for fault diagnosis.
- External validation across unseen equipment.
- More comprehensive uncertainty calibration.
- Authentication and secure MQTT communication.
- Production deployment and monitoring.
- Model drift detection and automated retraining.
- Integration with physical PLCs and industrial equipment.

## 14. Project Status

**Core development completed.**

The project includes implemented and tested research pipelines, trained models, an API backend, web interfaces, industrial connectivity demonstrations, database integration and automated tests.

Documentation, final deployment and presentation preparation remain part of the finalisation process.

---

## Author

**Saleek Ali Vallikkad**

M.Sc. Data Science  
University of Europe for Applied Sciences, Germany

GitHub: https://github.com/saleekali

---

*Industrial AI – Asset Health Intelligence: An Explainable Machine Learning and Deep Learning Approach to Predictive Maintenance.*