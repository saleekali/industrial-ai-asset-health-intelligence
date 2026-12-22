from pathlib import Path
import pandas as pd

import streamlit as st


# ============================================================
# SECTION HEADER
# ============================================================

def render_section_header(title, description=None):
    st.header(title)

    if description:
        st.caption(description)


# ============================================================
# API STATUS
# ============================================================

def render_api_status(api_data):
    if api_data:
        status = api_data.get("status", "unknown")

        if status.lower() in ("ok", "healthy", "success"):
            st.success("API Status: Online")
        else:
            st.warning(f"API Status: {status}")
    else:
        st.error("API Status: Offline")


# ============================================================
# MODEL CARDS
# ============================================================

def render_model_cards(models_data):
    if not models_data:
        st.warning("Model information is currently unavailable.")
        return

    models = models_data.get("models", [])

    if not models:
        st.info("No models are currently registered.")
        return

    columns = st.columns(min(len(models), 3))

    for index, model in enumerate(models):
        column = columns[index % len(columns)]

        if isinstance(model, dict):
            name = model.get(
                "name",
                model.get("model", f"Model {index + 1}")
            )
            description = model.get(
                "description",
                model.get("task", "AI prediction model")
            )
            status = (
                "Available"
                if model.get("available", True)
                else "Unavailable"
            )
        else:
            name = str(model)
            description = "AI prediction model"
            status = "Available"

        with column:
            with st.container(border=True):
                st.subheader(str(name))
                st.caption(str(description))
                st.success(str(status))


# ============================================================
# NASA RUL PREDICTION RESULT
# ============================================================

def render_prediction_result(result):
    if not result:
        st.error("No prediction result received.")
        return

    prediction = result.get("prediction", result)

    if not isinstance(prediction, dict):
        st.error("Invalid prediction response.")
        return

    rul = prediction.get(
        "predicted_rul_cycles",
        prediction.get("predicted_rul")
    )

    model = prediction.get(
        "model",
        result.get("model", "N/A")
    )

    engine_id = prediction.get(
        "engine_id",
        result.get("engine_id", "N/A")
    )

    last_cycle = prediction.get(
        "last_cycle",
        result.get("last_cycle", "N/A")
    )

    st.divider()
    st.subheader("Remaining Useful Life Results")

    if rul is not None:
        st.metric(
            "Predicted Remaining Useful Life",
            f"{float(rul):.2f} cycles"
        )
    else:
        st.warning("RUL value was not found in the API response.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Engine ID", str(engine_id))

    with col2:
        st.metric("Last Observed Cycle", str(last_cycle))

    with col3:
        st.metric("Prediction Model", str(model))

    st.caption(
        "Prediction generated using NASA C-MAPSS FD001 data."
    )


# ============================================================
# PADERBORN ANOMALY DETECTION RESULT
# ============================================================

def render_anomaly_result(result):
    if not result:
        st.error("No anomaly detection result received.")
        return

    prediction = result.get("prediction", result)

    if not isinstance(prediction, dict):
        st.error("Invalid anomaly detection response.")
        return

    classification = prediction.get(
        "classification",
        "UNKNOWN",
    )

    score = prediction.get("anomaly_score")
    threshold = prediction.get("threshold")
    sample_count = prediction.get("sample_count")
    sampling_rate = prediction.get("sampling_rate_hz")

    st.divider()

    if classification == "HEALTHY":
        st.success("Bearing condition: HEALTHY")

    elif classification == "ANOMALY":
        st.error("Bearing condition: ANOMALY DETECTED")

    else:
        st.warning("Unknown bearing classification.")

    st.subheader("Anomaly Detection Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Classification", classification)

    with col2:
        st.metric(
            "Anomaly Score",
            f"{score:.5f}" if score is not None else "N/A",
        )

    with col3:
        st.metric(
            "Decision Threshold",
            f"{threshold:.2f}"
            if threshold is not None
            else "N/A",
        )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Samples Processed",
            f"{sample_count:,}"
            if sample_count is not None
            else "N/A",
        )

    with col2:
        st.metric(
            "Sampling Frequency",
            f"{sampling_rate / 1000:.2f} kHz"
            if sampling_rate is not None
            else "N/A",
        )

    st.subheader("Recording Information")

    st.write(
        f"**Recording:** "
        f"{prediction.get('recording_name', 'N/A')}"
    )

    st.write(
        f"**Bearing ID:** "
        f"{prediction.get('bearing_id') or 'Not supplied'}"
    )

    st.write(
        f"**Model:** "
        f"{prediction.get('model', 'N/A')}"
    )

    st.write(
        f"**Dataset:** "
        f"{result.get('dataset', 'N/A')}"
    )

    st.write("**Features used:**")

    st.code(
        ", ".join(prediction.get("features_used", [])),
        language="text",
    )


# ============================================================
# PADERBORN FAULT DIAGNOSIS RESULT
# ============================================================

def render_fault_result(result):
    if not result:
        st.error("No fault diagnosis result received.")
        return

    prediction = result.get("prediction", result)

    if not isinstance(prediction, dict):
        st.error("Invalid fault diagnosis response.")
        return

    predicted_class = prediction.get(
        "predicted_class",
        "unknown",
    )

    classification = prediction.get(
        "classification",
        predicted_class,
    )

    confidence = prediction.get("confidence")

    class_probabilities = prediction.get(
        "class_probabilities",
        {},
    )

    st.divider()
    st.subheader("Bearing Fault Diagnosis Results")

    # Main classification result
    if predicted_class == "healthy":
        st.success("Predicted Bearing Condition: HEALTHY")

    elif predicted_class == "outer_race":
        st.error("Predicted Bearing Fault: OUTER RACE")

    elif predicted_class == "inner_race":
        st.error("Predicted Bearing Fault: INNER RACE")

    elif predicted_class == "combined_inner_outer":
        st.error("Predicted Bearing Fault: COMBINED INNER + OUTER")

    else:
        st.warning(
            f"Predicted Classification: {classification}"
        )

    # Main metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted Class",
            str(predicted_class).replace("_", " ").title(),
        )

    with col2:
        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
            if confidence is not None
            else "N/A",
        )

    with col3:
        st.metric(
            "Model",
            prediction.get("model", "Random Forest"),
        )

    # Probability breakdown
    st.divider()
    st.subheader("Fault Probability Analysis")

    if class_probabilities:

        display_names = {
            "healthy": "Healthy",
            "outer_race": "Outer Race",
            "inner_race": "Inner Race",
            "combined_inner_outer": "Combined Inner + Outer",
        }

        for class_name, probability in class_probabilities.items():

            try:
                probability = float(probability)
            except (TypeError, ValueError):
                continue

            label = display_names.get(
                class_name,
                class_name.replace("_", " ").title(),
            )

            st.write(
                f"**{label}: {probability * 100:.2f}%**"
            )

            st.progress(
                max(0.0, min(1.0, probability))
            )

    else:
        st.info("Class probability information is unavailable.")

    # Recording information
    st.divider()
    st.subheader("Recording Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Samples Processed",
            f"{prediction.get('sample_count'):,}"
            if prediction.get("sample_count") is not None
            else "N/A",
        )

    with col2:
        sampling_rate = prediction.get("sampling_rate_hz")

        st.metric(
            "Sampling Frequency",
            f"{sampling_rate / 1000:.2f} kHz"
            if sampling_rate is not None
            else "N/A",
        )

    st.write(
        f"**Recording:** "
        f"{prediction.get('recording_name', 'N/A')}"
    )

    st.write(
        f"**Bearing ID:** "
        f"{prediction.get('bearing_id') or 'Not supplied'}"
    )

    st.write(
        f"**Dataset:** "
        f"{result.get('dataset', 'N/A')}"
    )

    st.write("**Features used:**")

    st.code(
        ", ".join(prediction.get("features_used", [])),
        language="text",
    )

# ============================================================
# EXPLAINABLE AI - NASA RANDOM FOREST SHAP
# ============================================================

def render_shap_explanations():

    st.subheader("NASA FD001 - Random Forest Explainability")

    project_root = Path(__file__).resolve().parents[1]

    shap_dir = (
        project_root
        / "experiments"
        / "random_forest_fd001"
        / "shap"
    )

    importance_path = shap_dir / "global_shap_importance.csv"

    summary_path = shap_dir / "shap_summary.png"

    global_path = shap_dir / "shap_global_importance.png"

    waterfall_path = shap_dir / "shap_waterfall_engine_1.png"

    # --------------------------------------------------------
    # LOAD GLOBAL SHAP DATA
    # --------------------------------------------------------

    if not importance_path.exists():
        st.error("Global SHAP importance file was not found.")
        return

    importance_df = pd.read_csv(importance_path)

    required_columns = [
        "feature",
        "mean_absolute_shap",
    ]

    if not all(
        column in importance_df.columns
        for column in required_columns
    ):
        st.error("Invalid SHAP importance CSV structure.")
        return

    importance_df = importance_df.sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    # --------------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------------

    st.markdown("### Analysis Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Explained Engines",
            "20",
        )

    with col2:
        st.metric(
            "Engine Cycle",
            "100",
        )

    with col3:
        st.metric(
            "Features Analysed",
            len(importance_df),
        )

    st.caption(
        "Existing validation-set SHAP analysis. "
        "These results explain the Random Forest model "
        "for the evaluated cycle-100 observations."
    )

    st.divider()

    # --------------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------------

    st.markdown("### Global Feature Importance")

    st.write(
        "Features are ranked by their mean absolute SHAP values. "
        "Higher values indicate greater average contribution magnitude."
    )

    top_n = st.slider(
        "Number of features to display",
        min_value=5,
        max_value=min(30, len(importance_df)),
        value=15,
        step=5,
    )

    top_features = importance_df.head(top_n).copy()

    st.dataframe(
        top_features,
        hide_index=True,
        use_container_width=True,
    )

    st.bar_chart(
        top_features.set_index("feature")[
            "mean_absolute_shap"
        ],
        horizontal=True,
    )

    # --------------------------------------------------------
    # GLOBAL SHAP VISUALIZATIONS
    # --------------------------------------------------------

    st.divider()

    st.markdown("### SHAP Summary Plot")

    if summary_path.exists():
        st.image(
            str(summary_path),
            caption="SHAP summary across 20 validation engines",
            use_container_width=True,
        )
    else:
        st.warning("SHAP summary image is unavailable.")

    st.divider()

    st.markdown("### SHAP Global Importance Plot")

    if global_path.exists():
        st.image(
            str(global_path),
            caption="Global mean absolute SHAP importance",
            use_container_width=True,
        )
    else:
        st.warning("Global SHAP image is unavailable.")

    # --------------------------------------------------------
    # INDIVIDUAL ENGINE EXPLANATION
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Individual Engine Explanation")

    st.info(
        "This is the previously generated explanation for "
        "validation Engine 1 at cycle 100. It is a fixed "
        "research example, not a live explanation of an "
        "arbitrary dashboard prediction."
    )

    if waterfall_path.exists():
        st.image(
            str(waterfall_path),
            caption="SHAP waterfall - Engine 1, Cycle 100",
            use_container_width=True,
        )
    else:
        st.warning("Individual SHAP waterfall image is unavailable.")

    # --------------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Model Interpretation")

    st.write(
        "The existing SHAP analysis identifies sensor 4 "
        "rolling mean over 10 cycles as the highest-ranked "
        "feature, followed by sensor 21 rolling mean over "
        "10 cycles and sensor 4 rolling mean over 5 cycles."
    )

    st.warning(
        "SHAP values explain the Random Forest model's "
        "prediction behaviour. They do not establish "
        "causality or prove physical failure mechanisms."
    )
