# Industrial AI – Asset Health Intelligence

### Explainable AI-Based Predictive Maintenance Using Machine Learning and Deep Learning

An integrated predictive maintenance platform combining Remaining Useful Life (RUL) estimation, bearing anomaly detection, fault diagnosis, Explainable AI and industrial IoT data connectivity.

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.13-blue?logo=python](https://img.shields.io/badge/Python-3.13-blue?logo=python)" alt="Python"/>   \<img src="[https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)" alt="FastAPI"/>   \<img src="[https://img.shields.io/badge/Next.js-Frontend-black?logo=next.js](https://img.shields.io/badge/Next.js-Frontend-black?logo=next.js)" alt="Next.js"/>   \<img src="[https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch)" alt="PyTorch"/>   \<img src="[https://img.shields.io/badge/Tests-61%20Passed-success](https://img.shields.io/badge/Tests-61%20Passed-success)" alt="Tests"/> \</p>

\<p align="center">   \<a href="[https://github.com/saleekali/industrial-ai-asset-health-intelligence](https://github.com/saleekali/industrial-ai-asset-health-intelligence)">GitHub Repository\</a> \</p>

---

## 1. Project Overview

Industrial AI – Asset Health Intelligence is a machine learning and deep learning platform developed to investigate and demonstrate predictive maintenance techniques for industrial equipment.

Traditional maintenance approaches often depend on scheduled inspections or reactive maintenance after equipment failure. This project investigates how data-driven techniques can support earlier identification of abnormal equipment behaviour, potential bearing faults and equipment degradation.

The platform combines two independent research pipelines:

- **NASA C-MAPSS FD001:** Turbofan engine degradation modelling and Remaining Useful Life prediction.
- **Paderborn University Bearing Dataset:** Vibration-based bearing anomaly detection and fault diagnosis.

The developed models are integrated into an application architecture containing a FastAPI backend, Next.js frontend, TimescaleDB storage and simulated industrial connectivity using MQTT and OPC UA.

The objective is to demonstrate an end-to-end predictive maintenance research platform rather than a certified industrial safety system.

## 2. Application Screenshots

### Fleet Command Centre

The main dashboard provides an overview of registered assets, machine operating status, condition warnings, sensor activity and available AI services.



### Predictive Maintenance – RUL Prediction

The predictive maintenance interface accepts NASA C-MAPSS engine-cycle data and provides Remaining Useful Life estimates using the integrated prediction models.



### Bearing Fault and Anomaly Diagnostics

The diagnostics interface accepts Paderborn MATLAB vibration recordings and provides anomaly detection and fault diagnosis through the deployed models.



### Live Industrial Machine Monitoring

The industrial monitoring interface displays machine readings received through the industrial data ingestion API.



## 3. Key Features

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

### Explainable Artificial Intelligence

- SHAP global feature importance.
- Local prediction explanations.
- Feature contribution analysis.
- Interpretation of sensor-related model behaviour.

### Industrial Connectivity

- MQTT sensor data publishing and ingestion.
- OPC UA client integration with a simulated server.
- FastAPI sensor ingestion endpoints.
- TimescaleDB-backed persistent storage.
- Industrial machine monitoring and historical readings.

### Web Application

- Interactive Next.js dashboard.
- Predictive maintenance interface.
- Bearing diagnostics interface.
- Industrial machine monitoring.
- FastAPI backend integration.
- Visualisation of machine health and sensor readings.

## 4. System Architecture

The project uses separate research pipelines for NASA C-MAPSS and Paderborn bearing data. Their results are integrated through a common application layer.

```mermaid
flowchart TB
    A["Research Datasets"]

    A --> B["NASA C-MAPSS FD001"]
    A --> C["Paderborn Bearing Dataset"]

    B --> D["Data Processing and Feature Engineering"]
    C --> E["Signal Processing and Feature Extraction"]

    D --> F["RUL Prediction Models"]
    E --> G["Anomaly Detection - One-Class SVM"]
    E --> H["Fault Diagnosis - Random Forest"]

    F --> I["Model Evaluation"]
    G --> I
    H --> I

    I --> J["Explainable AI - SHAP"]
    J --> K["FastAPI Backend"]

    K --> L["Next.js Web Application"]

    M["MQTT Broker"] --> N["Industrial Data Ingestion"]
    O["OPC UA Simulator"] --> N
    P["Sensor Simulator / API Clients"] --> N

    N --> Q["TimescaleDB"]
    Q --> K
```

### Technology Stack

| Layer                    | Technologies               |
| ------------------------ | -------------------------- |
| Programming              | Python                     |
| Data Processing          | Pandas, NumPy              |
| Signal Processing        | SciPy                      |
| Machine Learning         | Scikit-learn, XGBoost      |
| Deep Learning            | PyTorch                    |
| Explainable AI           | SHAP                       |
| Backend                  | FastAPI                    |
| Frontend                 | Next.js, React, TypeScript |
| UI Styling               | Tailwind CSS               |
| Visualisation            | Recharts                   |
| Database                 | PostgreSQL, TimescaleDB    |
| Messaging                | MQTT, Mosquitto            |
| Industrial Communication | OPC UA, asyncua            |
| Testing                  | Pytest                     |
| Infrastructure           | Docker Compose             |
| Version Control          | Git, GitHub                |

## 5. Research Datasets

### 5.1 NASA C-MAPSS FD001

**Purpose:** Turbofan engine degradation modelling and Remaining Useful Life estimation.

The FD001 subset contains simulated turbofan engine run-to-failure trajectories and multivariate sensor measurements.

Dataset characteristics:

| Characteristic          |  Value |
| ----------------------- | -----: |
| Training trajectories   | 20,631 |
| Test trajectories       | 13,096 |
| Training engines        |    100 |
| Test engines            |    100 |
| RUL ground-truth values |    100 |
| Operating conditions    |      1 |
| Fault modes             |      1 |

Models developed:

- Random Forest Regressor.
- XGBoost Regressor.
- LSTM neural network.

The LSTM model uses sequential sensor data and was evaluated against traditional machine learning baselines.

### 5.2 Paderborn University Bearing Dataset

**Purpose:** Bearing condition monitoring, anomaly detection and fault diagnosis.

The project processes vibration recordings from the Paderborn University Bearing Data Center.

Dataset processing summary:

| Characteristic                  | Value |
| ------------------------------- | ----: |
| Independent bearings            |    32 |
| Recordings identified           | 2,560 |
| Successfully parsed recordings  | 2,559 |
| Unusual MAT-file parsing issues |     1 |
| Extracted features              |    29 |
| Operating conditions            |     4 |

The processed feature dataset contains 2,559 recordings and 39 columns, including metadata and extracted features.

The project evaluates bearing-level performance using bearing-aware cross-validation to avoid treating recordings from the same bearing as independent test subjects.

### Dataset Sources

- [NASA C-MAPSS Turbofan Engine Degradation Dataset](https://data.nasa.gov/)
- [Paderborn University Bearing Data Center](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)

Dataset attribution and applicable licence conditions must be respected. NASA C-MAPSS is a simulated degradation benchmark, and the Paderborn dataset represents laboratory bearing measurements.

The two datasets represent different equipment types and are processed through separate pipelines rather than artificially combined into one dataset.

## 6. Experimental Results

### 6.1 NASA C-MAPSS FD001 – RUL Prediction

Held-out test results:

| Model         |         MAE |        RMSE | Mean NASA Score |
| ------------- | ----------: | ----------: | --------------: |
| Random Forest |     23.1138 |     33.4616 |      2,282.4702 |
| XGBoost       |     25.5218 |     35.5235 |      1,445.4928 |
| LSTM          | **18.1466** | **25.4420** |    **408.0481** |

**Main finding:** The LSTM achieved the strongest performance among the evaluated models on the held-out FD001 test set.

The NASA scoring function penalises late RUL predictions more heavily than early predictions. Lower scores indicate better performance.

### 6.2 Paderborn – Bearing Anomaly Detection

The selected One-Class SVM anomaly detection approach was evaluated using nested bearing-level cross-validation.

| Metric            | Result |
| ----------------- | -----: |
| Accuracy          | 90.63% |
| Balanced Accuracy | 87.82% |
| Precision         | 96.00% |
| Recall            | 92.31% |
| F1-score          | 94.12% |
| ROC-AUC           | 96.79% |

Confusion matrix:

|                | Predicted Healthy | Predicted Damaged |
| -------------- | ----------------: | ----------------: |
| Actual Healthy |                 5 |                 1 |
| Actual Damaged |                 2 |                24 |

These results represent internal cross-validation performance, not independent external validation.

### 6.3 Paderborn – Fault Diagnosis

The bearing-level three-fold cross-validation comparison produced the following results:

| Model         | Accuracy | Balanced Accuracy | Macro F1 |
| ------------- | -------: | ----------------: | -------: |
| Random Forest |   62.50% |            59.28% |   61.90% |
| XGBoost       |   53.13% |                 — |        — |
| 1D CNN        |   53.13% |            50.76% |   50.91% |

The Random Forest achieved the strongest accuracy among these evaluated models. However, the results also show that fault classification remains challenging, particularly for underrepresented fault classes.

The combined-fault class contains very few independent bearings, limiting the strength of conclusions for that class.

## 7. Explainable AI

SHAP was used to investigate the influence of engineered sensor features on the Random Forest RUL model.

The leading features in the global analysis included:

- Sensor 4 rolling mean over 10 cycles.
- Sensor 21 rolling mean over 10 cycles.
- Sensor 4 rolling mean over 5 cycles.
- Sensor 9 rolling mean over 10 cycles.
- Sensor 11 rolling mean over 5 cycles.

The project includes global feature importance and local prediction explanations.

SHAP values explain model behaviour and feature contributions. They should not be interpreted as proof of physical causation.

## 8. Backend API

The FastAPI application exposes prediction, explainability and industrial data endpoints.

**Local development base URL:**

`http://127.0.0.1:8000`

**Interactive API documentation:**

`http://127.0.0.1:8000/docs`

### Main Endpoints

| Method | Endpoint                                     | Purpose                      |
| ------ | -------------------------------------------- | ---------------------------- |
| GET    | `/health`                                    | Application health checks    |
| GET    | `/models`                                    | Available model information  |
| POST   | `/predict/rul`                               | RUL prediction               |
| POST   | `/explain/rul`                               | RUL model explanation        |
| POST   | `/predict/anomaly`                           | Bearing anomaly prediction   |
| POST   | `/predict/fault`                             | Bearing fault classification |
| POST   | `/industrial/machines/readings`              | Ingest machine readings      |
| GET    | `/industrial/machines`                       | List monitored machines      |
| GET    | `/industrial/machines/{machine_id}/readings` | Retrieve historical readings |
| GET    | `/industrial/machines/{machine_id}/latest`   | Retrieve latest reading      |

## 9. Industrial IoT Connectivity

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

## 10. Repository Structure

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
│   ├── screenshots/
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

## 11. Installation and Local Setup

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

## 12. Testing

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

## 13. Research Limitations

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

## 14. Future Improvements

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

## 15. Project Status

**Core development completed.**

The project includes implemented and tested research pipelines, trained models, an API backend, web interfaces, industrial connectivity demonstrations, database integration and automated tests.

Documentation, final deployment and presentation preparation remain part of the finalisation process.

---

## Author

**Saleek Ali Vallikkad**

M.Sc. Data Science
University of Europe for Applied Sciences, Germany

GitHub: [saleekali](https://github.com/saleekali)

Project Repository: [Industrial AI – Asset Health Intelligence](https://github.com/saleekali/industrial-ai-asset-health-intelligence)

---

*Industrial AI – Asset Health Intelligence: An Explainable Machine Learning and Deep Learning Approach to Predictive Maintenance.*
