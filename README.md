# Industrial AI
## Explainable AI-Based Predictive Maintenance for Industrial Equipment Using Machine Learning and Deep Learning

**Project Name:** Industrial AI – Intelligent Asset Health Monitoring and Predictive Maintenance

**Project Domain:** Machine Learning | Deep Learning | Predictive Analytics | Explainable AI

**Application Type:** Intelligent Predictive Maintenance Web Application

**Project Status:** In Development

---

## 1. Project Overview

Industrial AI is an advanced machine learning and deep learning project focused on developing an intelligent predictive maintenance system for industrial equipment.

Traditional maintenance approaches often depend on scheduled inspections or reactive maintenance after equipment failure. These approaches can result in unexpected downtime, operational inefficiencies and increased maintenance costs.

This project investigates how artificial intelligence can support predictive maintenance by analysing equipment sensor measurements and vibration signals to identify abnormal operating behaviour, diagnose potential faults and estimate the Remaining Useful Life (RUL) of equipment.

The proposed system incorporates machine learning, deep learning and Explainable Artificial Intelligence (XAI) to develop predictive models whose outputs can be evaluated and interpreted.

The project will also include a web-based application through which users can interact with the developed models and explore equipment health analysis and predictions.

## 2. Problem Statement

Industrial equipment operates under different operating conditions and can gradually develop mechanical faults and performance degradation.

Identifying these problems before equipment failure is challenging because equipment generates complex sensor measurements and vibration signals that require systematic analysis.

The project addresses this challenge by investigating data-driven approaches for:

- Detecting abnormal equipment behaviour.
- Identifying potential equipment faults.
- Estimating equipment degradation and Remaining Useful Life.
- Explaining the factors influencing machine learning predictions.

The objective is to develop and evaluate an intelligent predictive maintenance framework using established research datasets.

## 3. Aim and Objectives

### Main Aim

To design, develop and evaluate an explainable machine learning-based predictive maintenance system capable of detecting equipment anomalies, diagnosing faults and estimating the Remaining Useful Life of industrial equipment.

### Research Objectives

1. Investigate existing predictive maintenance approaches and relevant research.
2. Acquire and analyse publicly available industrial equipment datasets.
3. Perform data preprocessing, signal processing and feature engineering.
4. Develop machine learning models for equipment anomaly detection.
5. Develop classification models for equipment fault diagnosis.
6. Investigate deep learning approaches for vibration-based fault identification.
7. Develop predictive models for Remaining Useful Life estimation.
8. Apply Explainable AI techniques to interpret model predictions.
9. Evaluate and compare the developed models using appropriate performance metrics.
10. Develop an interactive web application to demonstrate the predictive maintenance system.

## 4. Research Datasets

The project will use two established research datasets representing different equipment systems.

### 4.1 Paderborn University Bearing Dataset

**Research Application:** Bearing condition monitoring and fault diagnosis.

**Proposed Uses:**
- Vibration signal analysis.
- Signal preprocessing and transformation.
- Statistical and frequency-domain feature extraction.
- Bearing condition classification.
- Anomaly detection.
- Deep learning-based fault diagnosis.

**Dataset Source:**

https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter

**Dataset Attribution and Licensing:**

The dataset documentation and applicable licence terms will be reviewed before downloading and using the data. The applicable Creative Commons Attribution-NonCommercial 4.0 terms require attribution and restrict commercial use.

### 4.2 NASA C-MAPSS Dataset

**Research Application:** Turbofan engine degradation modelling and Remaining Useful Life prediction.

**Proposed Uses:**
- Multivariate sensor analysis.
- Engine degradation analysis.
- Time-series preprocessing.
- Feature selection and engineering.
- Remaining Useful Life estimation.
- Regression and deep learning model comparison.

**Dataset Source:**

https://data.nasa.gov/

**Dataset Reference:** NASA C-MAPSS Turbofan Engine Degradation Simulation Data.

The project will initially investigate the FD001 subset before considering more complex subsets.

### Dataset Integration Strategy

The Paderborn and NASA C-MAPSS datasets represent different equipment types and physical systems.

Therefore, they will be processed and modelled through separate pipelines rather than artificially combined into one dataset.

The results will be compared at the methodology and model-evaluation level where appropriate.

## 5. Proposed System Modules

### Module 1: Data Engineering and Signal Processing

- Dataset acquisition and validation.
- Data quality assessment.
- Missing-value and duplicate analysis where applicable.
- Vibration signal processing.
- Statistical and frequency-domain feature extraction.
- Exploratory Data Analysis.

### Module 2: Anomaly Detection

Investigate methods for identifying unusual equipment behaviour.

Proposed algorithms:
- Isolation Forest.
- One-Class Support Vector Machine.
- Autoencoder-based anomaly detection.

### Module 3: Equipment Fault Diagnosis

Develop models to classify equipment conditions and identify faults.

Proposed algorithms:
- Random Forest.
- XGBoost.
- One-dimensional Convolutional Neural Network (1D CNN).

### Module 4: Remaining Useful Life Prediction

Develop predictive models to estimate the remaining operating life of equipment using NASA C-MAPSS data.

Proposed algorithms:
- Random Forest Regression.
- XGBoost Regression.
- Long Short-Term Memory (LSTM) networks.

### Module 5: Explainable Artificial Intelligence

Investigate model interpretability and explainability using:

- SHAP global feature importance.
- SHAP local prediction explanations.
- Feature contribution analysis.
- Comparison of explanations across models.

### Module 6: Web Application

Develop an interactive web application that presents model outputs and predictive maintenance analysis.

Proposed features:
- Equipment health overview.
- Sensor data visualisation.
- Anomaly detection results.
- Fault diagnosis predictions.
- Remaining Useful Life predictions.
- Explainable AI visualisations.
- Model evaluation summaries.

## 6. Research Questions

The project will investigate the following research questions:

**RQ1:** How effectively can vibration signals be used to distinguish healthy and faulty bearing conditions?

**RQ2:** Does feature engineering improve fault diagnosis performance compared with using basic statistical features?

**RQ3:** How effectively can unsupervised machine learning algorithms identify abnormal equipment behaviour?

**RQ4:** How do traditional machine learning models compare with deep learning approaches for vibration-based fault diagnosis?

**RQ5:** How accurately can machine learning and deep learning models estimate Remaining Useful Life using NASA C-MAPSS data?

**RQ6:** How can Explainable AI techniques improve the interpretability of predictive maintenance model outputs?

**RQ7:** How robust are the developed models under changes in noise levels and operating conditions?

## 7. Proposed Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Signal Processing | SciPy |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Deep Learning | PyTorch |
| Explainable AI | SHAP |
| Experiment Tracking | MLflow |
| Backend | FastAPI |
| Frontend | Streamlit |
| Testing | Pytest |
| Deployment | Docker |
| Development Environment | VS Code, JupyterLab |
| Version Control | Git and GitHub |

## 8. Proposed System Architecture

The system will follow a modular architecture.

```text
Research Datasets
       |
       v
Data Acquisition and Validation
       |
       v
Data Preprocessing
       |
       v
Feature Engineering
       |
       +-------------------------------+
       |                               |
       v                               v
Paderborn Pipeline               NASA C-MAPSS Pipeline
       |                               |
       v                               v
Anomaly Detection                Degradation Modelling
       |                               |
       v                               v
Fault Diagnosis                  RUL Prediction
       |                               |
       +---------------+---------------+
                       |
                       v
             Model Evaluation
                       |
                       v
                Explainable AI
                       |
                       v
                FastAPI Backend
                       |
                       v
              Streamlit Dashboard
                       |
                       v
             Predictive Maintenance
                Demonstration
```

## 9. Model Evaluation Strategy

Model performance will be evaluated using metrics appropriate to each machine learning task.

| Task | Evaluation Metrics |
|---|---|
| Fault Classification | Accuracy, Precision, Recall, Macro F1-score, Confusion Matrix |
| Anomaly Detection | Precision, Recall, F1-score, ROC-AUC and PR-AUC where applicable |
| RUL Prediction | MAE, RMSE and NASA scoring function |
| Model Interpretability | SHAP feature contributions and explanation consistency |
| Robustness | Performance under controlled noise and operating-condition changes |

Appropriate validation strategies will be used to prevent data leakage.

For time-dependent and equipment-dependent data, data splitting will respect the underlying unit and temporal structure.

Final performance values will be reported only after actual experiments have been completed.

## 10. Application Architecture

The proposed application will use a separate frontend and backend.

**Frontend – Streamlit**

Responsible for:
- Interactive dashboard.
- Data visualisation.
- Prediction results.
- Equipment condition summaries.
- Explainability visualisations.

**Backend – FastAPI**

Responsible for:
- Receiving prediction requests.
- Loading trained machine learning models.
- Processing input data.
- Returning prediction results.
- Providing model inference endpoints.

**Model Layer**

Responsible for:
- Anomaly detection.
- Fault diagnosis.
- Remaining Useful Life prediction.
- Explainable AI analysis.

## 11. Project Development Roadmap

| Phase | Development Activities |
|---|---|
| Phase 1 | Research, environment setup and project architecture |
| Phase 2 | Dataset acquisition, validation and exploratory analysis |
| Phase 3 | Signal processing and feature engineering |
| Phase 4 | Anomaly detection and fault diagnosis |
| Phase 5 | Deep learning model development |
| Phase 6 | Remaining Useful Life prediction |
| Phase 7 | Explainable AI and robustness evaluation |
| Phase 8 | FastAPI and Streamlit development |
| Phase 9 | Integration, testing and deployment |
| Phase 10 | Final documentation and academic presentation |

The project will be developed incrementally, with each stage evaluated before proceeding to the next.

## 12. Expected Deliverables

The intended final deliverables are:

1. Documented and validated research datasets.
2. Reproducible data preprocessing pipelines.
3. Feature engineering and signal processing implementations.
4. Machine learning anomaly detection models.
5. Equipment fault diagnosis models.
6. Remaining Useful Life prediction models.
7. Explainable AI analysis.
8. Comparative model evaluation.
9. FastAPI prediction backend.
10. Streamlit predictive maintenance dashboard.
11. Automated testing and deployment configuration.
12. Technical documentation and research report.
13. GitHub repository containing the project source code and supporting documentation.
14. Final project presentation and demonstration.

## 13. Research Integrity and Limitations

The project will follow reproducible research and responsible machine learning practices.

- Public datasets will be appropriately attributed.
- Dataset licence conditions will be respected.
- Data preprocessing decisions will be documented.
- Training and testing data will be separated appropriately.
- Data leakage will be actively avoided.
- Model comparisons will use consistent evaluation procedures.
- Experimental results will not be fabricated.
- Limitations of simulated and laboratory datasets will be acknowledged.
- Predictive outputs will be presented as model estimates rather than guaranteed equipment failure predictions.

NASA C-MAPSS is a simulated turbofan engine degradation dataset. Its results will not be presented as direct validation on real commercial aircraft operations.

## 14. Repository Structure

```text
Industrial-AI-Asset-Health-Intelligence/
│
├── data/
│   ├── raw/
│   │   ├── paderborn/
│   │   └── nasa_cmapps/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── 01_data_understanding/
│   ├── 02_signal_processing/
│   ├── 03_anomaly_detection/
│   ├── 04_fault_diagnosis/
│   ├── 05_rul_prediction/
│   └── 06_explainable_ai/
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── anomaly_detection/
│   ├── fault_diagnosis/
│   ├── rul_prediction/
│   ├── evaluation/
│   ├── explainability/
│   └── utils/
│
├── models/
├── experiments/
├── api/
├── dashboard/
├── tests/
├── deployment/
│
├── reports/
│   ├── figures/
│   └── tables/
│
├── docs/
│   ├── research/
│   ├── datasets/
│   └── architecture/
│
└── README.md
```

## 15. Project Scope

This project focuses on the research, development and evaluation of predictive maintenance models using two established equipment datasets.

The Paderborn pipeline will investigate bearing condition monitoring and fault diagnosis, while the NASA C-MAPSS pipeline will investigate turbofan engine degradation and Remaining Useful Life prediction.

The final application will demonstrate the developed capabilities through an integrated web interface.

The scope of implementation and final model complexity will be guided by experimental findings, available computational resources and academic project requirements.

---

**Industrial AI – Intelligent Asset Health Monitoring and Predictive Maintenance**

*An Explainable Machine Learning and Deep Learning Approach to Industrial Equipment Failure Prediction.*