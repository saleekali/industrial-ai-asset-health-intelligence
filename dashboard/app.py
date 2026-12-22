import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import requests

# Ensure the project root is importable when Streamlit runs this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.api_client import (
    check_api_health,
    get_available_models,
    predict_rul,
    explain_rul,
    predict_anomaly,
    predict_fault,
)

from dashboard.components import (
    render_api_status,
    render_model_cards,
    render_prediction_result,
    render_section_header,
    render_anomaly_result,
    render_fault_result,
    render_shap_explanations,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Industrial AI | Asset Health Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# FUTURISTIC INDUSTRIAL THEME
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --bg: #080d16;
        --panel: #101b2a;
        --panel-2: #142337;
        --line: #233b52;
        --cyan: #38d9ff;
        --muted: #91a8bd;
    }

    .stApp {
        background:
            radial-gradient(
                circle at 12% 0%,
                rgba(25, 100, 145, .20),
                transparent 30%
            ),
            radial-gradient(
                circle at 90% 8%,
                rgba(20, 170, 190, .10),
                transparent 25%
            ),
            #080d16;
        color: #e8f2fb;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1421, #0a101a);
        border-right: 1px solid #20384d;
    }

    [data-testid="stSidebar"] * {
        color: #dceaf5;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #122236, #0e1928);
        border: 1px solid #29445c;
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 112px;
        box-shadow: 0 8px 24px rgba(0,0,0,.18);
    }

    div[data-testid="stMetricLabel"] {
        color: #9db5c9;
    }

    div[data-testid="stMetricValue"] {
        color: #e9f8ff;
    }

    .hero {
        padding: 28px 30px;
        border-radius: 16px;
        background: linear-gradient(
            115deg,
            rgba(13,35,55,.98),
            rgba(13,64,78,.88)
        );
        border: 1px solid #28617a;
        box-shadow: 0 12px 40px rgba(0,0,0,.25);
        margin-bottom: 22px;
        position: relative;
        overflow: hidden;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 240px;
        height: 240px;
        right: -65px;
        top: -110px;
        border: 1px solid rgba(56,217,255,.25);
        border-radius: 50%;
        box-shadow:
            0 0 0 24px rgba(56,217,255,.035),
            0 0 0 48px rgba(56,217,255,.025);
    }

    .hero h1 {
        color: #f3fbff;
        margin: 0 0 7px 0;
        letter-spacing: -.5px;
    }

    .hero p {
        color: #a9c5d8;
        font-size: 15px;
        margin: 0;
    }

    .eyebrow {
        color: #48dfff;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .status-strip {
        padding: 10px 14px;
        border: 1px solid #24445a;
        border-radius: 10px;
        background: rgba(15,31,47,.8);
        color: #a9c5d8;
        font-size: 12px;
        margin-bottom: 16px;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #087eaa, #12a9bd);
        border: 1px solid #36d8f4;
        color: white;
        border-radius: 9px;
    }

    div[data-testid="stDataFrame"],
    div[data-testid="stTable"] {
        border: 1px solid #263f55;
        border-radius: 10px;
        overflow: hidden;
    }

    hr {
        border-color: #20394f;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER: PREPARE NASA ENGINE HISTORY
# ============================================================

def prepare_nasa_engine_history(sensor_df):
    """Validate and convert uploaded NASA engine history."""

    required_columns = [
        "cycle",
        "setting_1",
        "setting_2",
        "setting_3",
        *[
            f"sensor_{i}"
            for i in range(1, 22)
        ],
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in sensor_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if sensor_df.empty:
        raise ValueError("The uploaded CSV is empty.")

    engine_df = sensor_df[required_columns].copy()

    for column in required_columns:
        engine_df[column] = pd.to_numeric(
            engine_df[column],
            errors="coerce",
        )

    if engine_df.isna().any().any():
        raise ValueError(
            "The uploaded CSV contains missing or non-numeric values."
        )

    if (engine_df["cycle"] <= 0).any():
        raise ValueError("Cycle values must be positive.")

    engine_df = engine_df.sort_values(
        "cycle"
    ).reset_index(drop=True)

    if engine_df["cycle"].duplicated().any():
        raise ValueError(
            "Duplicate cycle values were found."
        )

    return engine_df.to_dict(orient="records")


# ============================================================
# HELPER: LIVE SHAP RESULT
# ============================================================

def render_live_shap_result(response):
    """Display an individual NASA RUL SHAP explanation."""

    if not isinstance(response, dict):
        st.error("Invalid SHAP response received.")
        return

    prediction = response.get("prediction", {})
    explanation = response.get("explanation", {})

    if prediction:
        st.markdown("### Random Forest RUL prediction")

        predicted_rul = prediction.get(
            "predicted_rul_cycles",
            prediction.get("predicted_rul"),
        )

        if predicted_rul is not None:
            st.metric(
                "Predicted Remaining Useful Life",
                f"{float(predicted_rul):.2f} cycles",
            )

    if not explanation:
        st.warning(
            "The API returned a prediction but no SHAP explanation."
        )
        return

    st.markdown("### SHAP feature contributions")

    features = explanation.get("features", [])

    if not features:
        st.warning("No feature contribution data was returned.")
        st.json(response)
        return

    features_df = pd.DataFrame(features)

    required_columns = [
        "feature",
        "feature_value",
        "shap_value",
    ]

    missing = [
        column
        for column in required_columns
        if column not in features_df.columns
    ]

    if missing:
        st.error(
            f"SHAP response is missing fields: {missing}"
        )
        st.json(response)
        return

    features_df["shap_value"] = pd.to_numeric(
        features_df["shap_value"],
        errors="coerce",
    )

    features_df["feature_value"] = pd.to_numeric(
        features_df["feature_value"],
        errors="coerce",
    )

    features_df = features_df.sort_values(
        "shap_value",
        key=lambda values: values.abs(),
        ascending=False,
    )

    display_df = features_df.copy()

    display_df["direction"] = display_df["shap_value"].apply(
        lambda value: (
            "Increases RUL"
            if value > 0
            else "Decreases RUL"
            if value < 0
            else "No impact"
        )
    )

    display_df = display_df.rename(
        columns={
            "feature": "Feature",
            "feature_value": "Feature Value",
            "shap_value": "SHAP Value",
            "direction": "Impact",
        }
    )

    st.dataframe(
        display_df[
            [
                "Feature",
                "Feature Value",
                "SHAP Value",
                "Impact",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Feature impact visualization")

    chart_df = features_df[
        ["feature", "shap_value"]
    ].copy()

    chart_df = chart_df.set_index("feature")

    st.bar_chart(
        chart_df,
        horizontal=True,
        use_container_width=True,
    )

    st.caption(
        "Positive SHAP values increase the Random Forest "
        "predicted RUL relative to its baseline. Negative "
        "values decrease it. SHAP contributions are not causal."
    )

    note = explanation.get("note")
    if note:
        st.info(note)


# ============================================================
# HELPER: LIVE INDUSTRIAL MONITORING
# ============================================================

INDUSTRIAL_API_URL = "http://127.0.0.1:8000"


@st.fragment(run_every=2)
def render_live_industrial_monitoring():
    """Display recent simulated or ingested industrial machine readings."""

    st.markdown("### Connected industrial machines")
    st.caption(
        "This page refreshes automatically every 2 seconds. "
        "It displays readings currently held by the Industrial AI API."
    )

    try:
        machines_response = requests.get(
            f"{INDUSTRIAL_API_URL}/industrial/machines",
            timeout=5,
        )
        machines_response.raise_for_status()
        machines_payload = machines_response.json()

        if isinstance(machines_payload, dict):
            machines = machines_payload.get("machines", [])
        elif isinstance(machines_payload, list):
            machines = machines_payload
        else:
            machines = []

        machine_ids = []

        for machine in machines:
            if isinstance(machine, str):
                machine_ids.append(machine)
            elif isinstance(machine, dict):
                machine_id = (
                    machine.get("machine_id")
                    or machine.get("id")
                )
                if machine_id:
                    machine_ids.append(str(machine_id))

        machine_ids = sorted(set(machine_ids))

        if not machine_ids:
            st.info(
                "No machine readings have been received yet. Start the "
                "industrial data publisher or submit a reading through "
                "the API, then this page will update automatically."
            )
            return

        selected_machine = st.selectbox(
            "Select machine",
            machine_ids,
            key="industrial_monitor_machine",
        )

        readings_response = requests.get(
            f"{INDUSTRIAL_API_URL}/industrial/machines/"
            f"{selected_machine}/readings",
            params={"limit": 100},
            timeout=5,
        )
        readings_response.raise_for_status()
        readings_payload = readings_response.json()

        if isinstance(readings_payload, dict):
            readings = readings_payload.get("readings", [])
        elif isinstance(readings_payload, list):
            readings = readings_payload
        else:
            readings = []

        if not readings:
            st.warning(
                "No readings are available for this machine yet."
            )
            return

        readings_df = pd.DataFrame(readings)

        required_sensor_columns = [
            "vibration_rms_g",
            "temperature_c",
            "pressure_bar",
            "motor_current_a",
            "rotational_speed_rpm",
        ]

        missing_columns = [
            column
            for column in required_sensor_columns
            if column not in readings_df.columns
        ]

        if missing_columns:
            st.error(
                "The API response is missing expected sensor fields: "
                f"{', '.join(missing_columns)}"
            )
            st.json(readings_payload)
            return

        if "timestamp" in readings_df.columns:
            readings_df["timestamp"] = pd.to_datetime(
                readings_df["timestamp"],
                errors="coerce",
                utc=True,
            )

            readings_df = readings_df.sort_values(
                "timestamp"
            ).reset_index(drop=True)

        for column in required_sensor_columns:
            readings_df[column] = pd.to_numeric(
                readings_df[column],
                errors="coerce",
            )

        latest = readings_df.iloc[-1]

        # ----------------------------------------------------
        # CONFIGURABLE RULE-BASED CONDITION ALERTS
        # ----------------------------------------------------

        st.divider()
        st.markdown("### ⚠️ Automated condition assessment")
        st.caption(
            "Rule-based demonstration alerts using configurable thresholds. "
            "These values are not certified industrial safety limits."
        )

        threshold_defaults = {
            "Vibration RMS (g)": (
                "vibration_rms_g", 0.50, 1.00, "high"
            ),
            "Temperature (°C)": (
                "temperature_c", 70.0, 90.0, "high"
            ),
            "Pressure (bar)": (
                "pressure_bar", 4.0, 5.0, "high"
            ),
            "Motor current (A)": (
                "motor_current_a", 8.0, 11.0, "high"
            ),
            "Rotational speed (RPM)": (
                "rotational_speed_rpm", 1300.0, 1200.0, "low"
            ),
        }

        with st.expander(
            "Threshold configuration",
            expanded=False,
        ):
            threshold_columns = st.columns(2)
            configured_thresholds = {}

            for index, (
                sensor_name,
                (_, warning_default, critical_default, direction),
            ) in enumerate(threshold_defaults.items()):

                with threshold_columns[index % 2]:
                    st.markdown(f"**{sensor_name}**")

                    warning_value = st.number_input(
                        f"Warning threshold — {sensor_name}",
                        value=float(warning_default),
                        key=f"industrial_warning_{index}",
                        step=(
                            0.5
                            if direction == "low"
                            else 0.1
                        ),
                    )

                    critical_value = st.number_input(
                        f"Critical threshold — {sensor_name}",
                        value=float(critical_default),
                        key=f"industrial_critical_{index}",
                        step=(
                            0.5
                            if direction == "low"
                            else 0.1
                        ),
                    )

                    configured_thresholds[sensor_name] = (
                        warning_value,
                        critical_value,
                    )

        invalid_thresholds = []

        for sensor_name, (
            warning_value,
            critical_value,
        ) in configured_thresholds.items():

            direction = threshold_defaults[sensor_name][3]

            if (
                direction == "high"
                and warning_value >= critical_value
            ):
                invalid_thresholds.append(sensor_name)

            elif (
                direction == "low"
                and warning_value <= critical_value
            ):
                invalid_thresholds.append(sensor_name)

        if invalid_thresholds:
            st.error(
                "Invalid threshold configuration for: "
                + ", ".join(invalid_thresholds)
                + ". For high-limit sensors, critical must exceed warning. "
                "For rotational speed, critical must be below warning."
            )
            return

        sensor_alerts = []

        for sensor_name, (
            field,
            _,
            _,
            direction,
        ) in threshold_defaults.items():

            sensor_value = latest[field]

            if pd.isna(sensor_value):
                sensor_alerts.append(
                    ("WARNING", f"{sensor_name}: unavailable")
                )
                continue

            warning_value, critical_value = (
                configured_thresholds[sensor_name]
            )

            if direction == "high":
                if sensor_value >= critical_value:
                    level = "CRITICAL"
                elif sensor_value >= warning_value:
                    level = "WARNING"
                else:
                    level = "NORMAL"

            else:
                if sensor_value <= critical_value:
                    level = "CRITICAL"
                elif sensor_value <= warning_value:
                    level = "WARNING"
                else:
                    level = "NORMAL"

            if level != "NORMAL":
                sensor_alerts.append(
                    (
                        level,
                        f"{sensor_name}: {sensor_value:.2f} — {level}",
                    )
                )

        critical_alerts = [
            item
            for item in sensor_alerts
            if item[0] == "CRITICAL"
        ]

        warning_alerts = [
            item
            for item in sensor_alerts
            if item[0] == "WARNING"
        ]

        st.markdown("#### Overall machine condition")

        if critical_alerts:
            st.error(
                "🔴 CRITICAL CONDITION — One or more sensor readings "
                "crossed a critical threshold."
            )

            for _, message in critical_alerts:
                st.error(message)

            for _, message in warning_alerts:
                st.warning(message)

        elif warning_alerts:
            st.warning(
                "🟠 WARNING CONDITION — One or more sensor readings "
                "crossed a warning threshold."
            )

            for _, message in warning_alerts:
                st.warning(message)

        else:
            st.success(
                "🟢 NORMAL CONDITION — All monitored readings are "
                "within configured thresholds."
            )

        st.caption(
            "This assessment evaluates the latest reading only. "
            "It is not a validated fault diagnosis or safety system."
        )

        # ----------------------------------------------------
        # MACHINE STATUS
        # ----------------------------------------------------

        machine_status = str(
            latest.get("operating_status", "UNKNOWN")
        ).upper()

        st.divider()

        st.markdown(
            f"### Machine: `{selected_machine}`"
        )

        status_col, time_col, count_col = st.columns(3)

        with status_col:
            if machine_status == "RUNNING":
                st.success(
                    f"Operating status: {machine_status}"
                )
            elif machine_status == "IDLE":
                st.warning(
                    f"Operating status: {machine_status}"
                )
            elif machine_status == "STOPPED":
                st.error(
                    f"Operating status: {machine_status}"
                )
            else:
                st.info(
                    f"Operating status: {machine_status}"
                )

        with time_col:
            timestamp_value = latest.get("timestamp")

            if pd.notna(timestamp_value):
                st.metric(
                    "Latest reading",
                    timestamp_value.strftime("%H:%M:%S UTC"),
                )
            else:
                st.metric(
                    "Latest reading",
                    "Unavailable",
                )

        with count_col:
            st.metric(
                "Stored readings",
                len(readings_df),
            )

        # ----------------------------------------------------
        # SENSOR METRICS
        # ----------------------------------------------------

        st.markdown("### Latest sensor measurements")

        metric_definitions = [
            ("Vibration RMS", "vibration_rms_g", "g", 3),
            ("Temperature", "temperature_c", "°C", 1),
            ("Pressure", "pressure_bar", "bar", 2),
            ("Motor current", "motor_current_a", "A", 2),
            ("Rotational speed", "rotational_speed_rpm", "RPM", 0),
        ]

        for definitions in (
            metric_definitions[:3],
            metric_definitions[3:],
        ):
            metric_columns = st.columns(len(definitions))

            for column, (
                label,
                field,
                unit,
                decimals,
            ) in zip(metric_columns, definitions):

                value = latest[field]

                with column:
                    if pd.notna(value):
                        st.metric(
                            label,
                            f"{value:,.{decimals}f} {unit}",
                        )
                    else:
                        st.metric(
                            label,
                            "N/A",
                        )

        # ----------------------------------------------------
        # INDIVIDUAL SENSOR HISTORY CHARTS
        # ----------------------------------------------------

        st.divider()
        st.markdown("### Sensor history")

        chart_definitions = [
            ("Vibration RMS", "vibration_rms_g", "g"),
            ("Temperature", "temperature_c", "°C"),
            ("Pressure", "pressure_bar", "bar"),
            ("Motor current", "motor_current_a", "A"),
            ("Rotational speed", "rotational_speed_rpm", "RPM"),
        ]

        for index in range(
            0,
            len(chart_definitions),
            2,
        ):
            chart_columns = st.columns(2)

            for column, (
                label,
                field,
                unit,
            ) in zip(
                chart_columns,
                chart_definitions[index:index + 2],
            ):

                chart_data = pd.DataFrame({
                    f"{label} ({unit})": readings_df[
                        field
                    ].to_numpy()
                })

                if "timestamp" in readings_df.columns:
                    chart_data.index = (
                        readings_df["timestamp"].dt.strftime(
                            "%H:%M:%S"
                        )
                    )
                    chart_data.index.name = "Time (UTC)"

                with column:
                    st.markdown(
                        f"#### {label} ({unit})"
                    )

                    st.line_chart(
                        chart_data,
                        use_container_width=True,
                    )

        # ----------------------------------------------------
        # RECENT MACHINE READINGS TABLE
        # ----------------------------------------------------

        st.markdown("### Recent machine readings")

        display_df = readings_df.tail(20).iloc[::-1].copy()

        if "timestamp" in display_df.columns:
            display_df["timestamp"] = (
                display_df["timestamp"].dt.strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
            )

        display_df = display_df.rename(
            columns={
                "machine_id": "Machine ID",
                "machine_type": "Machine Type",
                "timestamp": "Timestamp",
                "vibration_rms_g": "Vibration RMS (g)",
                "temperature_c": "Temperature (°C)",
                "pressure_bar": "Pressure (bar)",
                "motor_current_a": "Motor Current (A)",
                "rotational_speed_rpm": "Speed (RPM)",
                "operating_status": "Operating Status",
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Note: simulator values are illustrative test data, not "
            "validated machine operating limits or safety thresholds. "
            "The current store is in memory and is cleared when the API restarts."
        )

    except requests.RequestException as exc:
        st.error(
            "Could not retrieve industrial machine data from the API. "
            "Make sure FastAPI is running at "
            f"{INDUSTRIAL_API_URL}. Details: {exc}"
        )

    except (ValueError, TypeError, KeyError) as exc:
        st.error(
            f"Unable to display industrial monitoring data: {exc}"
        )


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🏭 INDUSTRIAL AI")

st.sidebar.caption(
    "ASSET HEALTH INTELLIGENCE PLATFORM"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "SYSTEM MODULES",
    [
        "Overview",
        "RUL Prediction",
        "Anomaly Detection",
        "Fault Diagnosis",
        "Explainable AI",
        "Live SHAP Explanation",
        "Live Industrial Monitoring",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "AI INFERENCE ENGINE  |  INDUSTRIAL TELEMETRY"
)


# ============================================================
# API STATUS
# ============================================================

api_data = check_api_health()
models_data = get_available_models()


# ============================================================
# HERO HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">
            INDUSTRIAL INTELLIGENCE PLATFORM · ASSET OPERATIONS
        </div>
        <h1>Asset Health Intelligence</h1>
        <p>
            Predictive maintenance · Remaining useful life · Bearing diagnostics ·
            Explainable AI · Live industrial telemetry
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="status-strip">SYSTEM CONSOLE &nbsp; / &nbsp; '
    'AI INFERENCE SERVICES &nbsp; / &nbsp; INDUSTRIAL TELEMETRY</div>',
    unsafe_allow_html=True,
)

render_api_status(api_data)


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    render_section_header(
        "System Overview",
        "Monitor the status of the predictive maintenance platform.",
    )

    model_count = (
        len(models_data.get("models", []))
        if models_data
        else "N/A"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "AI Models",
            model_count,
            help="NASA RUL and Paderborn anomaly detection and fault diagnosis models.",
        )

    with col2:
        st.metric(
            "Prediction Engine",
            "Online" if api_data else "Offline",
        )

    with col3:
        st.metric(
            "Integrated Datasets",
            "2",
            help="NASA C-MAPSS FD001 and Paderborn Bearing Dataset.",
        )

    st.divider()

    render_section_header(
        "Available AI Models",
        "Models integrated into the Industrial AI inference platform.",
    )

    render_model_cards(models_data)

    st.divider()

    st.markdown("### Integrated Capabilities")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success(
            "**RUL Prediction**\n\n"
            "Random Forest, XGBoost and LSTM using NASA FD001."
        )

    with col2:
        st.success(
            "**Anomaly Detection**\n\n"
            "One-Class SVM using Paderborn vibration recordings."
        )

    with col3:
        st.success(
            "**Fault Diagnosis**\n\n"
            "Random Forest classification of four bearing conditions."
        )

    st.info(
        "Global and live SHAP-based explanations are available "
        "for the NASA FD001 Random Forest model."
    )


# ============================================================
# NASA RUL PREDICTION PAGE
# ============================================================

elif page == "RUL Prediction":

    render_section_header(
        "Remaining Useful Life Prediction",
        "Estimate the remaining useful life of a turbofan engine "
        "using NASA C-MAPSS FD001 sensor history.",
    )

    st.info(
        "Upload a CSV containing one engine's historical sensor readings. "
        "The LSTM requires at least 30 consecutive cycles."
    )

    engine_id = st.number_input(
        "Engine ID",
        min_value=1,
        value=1,
        step=1,
    )

    model_name = st.selectbox(
        "Select prediction model",
        [
            "lstm",
            "random_forest",
            "xgboost",
        ],
        format_func=lambda value: {
            "lstm": "LSTM (Deep Learning)",
            "random_forest": "Random Forest",
            "xgboost": "XGBoost",
        }[value],
    )

    st.markdown("### Sensor history input")

    uploaded_file = st.file_uploader(
        "Upload NASA engine cycle CSV",
        type=["csv"],
        key="nasa_csv_upload",
    )

    if uploaded_file is not None:

        try:
            sensor_df = pd.read_csv(uploaded_file)

            cycles = prepare_nasa_engine_history(
                sensor_df
            )

            st.success(
                f"Loaded {len(cycles)} sensor records."
            )

            st.dataframe(
                sensor_df.head(10),
                use_container_width=True,
            )

            if st.button(
                "Generate RUL Prediction",
                type="primary",
                use_container_width=True,
            ):

                try:
                    with st.spinner(
                        "Running AI inference..."
                    ):

                        result = predict_rul(
                            engine_id=int(engine_id),
                            model_name=model_name,
                            cycles=cycles,
                        )

                    st.divider()

                    render_prediction_result(result)

                except Exception as exc:
                    st.error(
                        f"Prediction failed: {exc}"
                    )

        except Exception as exc:
            st.error(
                f"Unable to process CSV: {exc}"
            )


# ============================================================
# PADERBORN ANOMALY DETECTION PAGE
# ============================================================

elif page == "Anomaly Detection":

    render_section_header(
        "Bearing Anomaly Detection",
        "Identify abnormal bearing behaviour using raw vibration signals "
        "and the Paderborn One-Class SVM model.",
    )

    st.info(
        "Upload an original Paderborn University .mat recording. "
        "The system extracts vibration features and evaluates "
        "the bearing using the trained anomaly detection model."
    )

    st.markdown("### Vibration recording input")

    uploaded_file = st.file_uploader(
        "Upload Paderborn MATLAB recording",
        type=["mat"],
        key="paderborn_upload",
        help="Upload an original Paderborn .mat vibration recording.",
    )

    if uploaded_file is not None:

        st.success(
            f"Recording loaded: {uploaded_file.name}"
        )

        st.write(
            f"File size: "
            f"{uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        if st.button(
            "Analyse Bearing Health",
            type="primary",
            use_container_width=True,
        ):

            try:
                with st.spinner(
                    "Processing vibration signal and running anomaly detection..."
                ):

                    result = predict_anomaly(
                        file_bytes=uploaded_file.getvalue(),
                        filename=uploaded_file.name,
                    )

                st.success(
                    "Bearing anomaly analysis completed successfully."
                )

                render_anomaly_result(result)

            except Exception as exc:
                st.error(
                    f"Anomaly detection failed: {exc}"
                )

    else:
        st.caption(
            "Waiting for a Paderborn .mat vibration recording."
        )


# ============================================================
# PADERBORN FAULT DIAGNOSIS PAGE
# ============================================================

elif page == "Fault Diagnosis":

    render_section_header(
        "Bearing Fault Diagnosis",
        "Identify and classify bearing faults using vibration signal "
        "features and the trained Random Forest model.",
    )

    st.info(
        "Upload an original Paderborn University .mat recording. "
        "The system extracts 29 vibration features and predicts "
        "one of four bearing conditions."
    )

    st.markdown("### Supported fault categories")

    col1, col2 = st.columns(2)

    with col1:
        st.success("Healthy Bearing")
        st.error("Outer Race Fault")

    with col2:
        st.warning("Inner Race Fault")
        st.info("Combined Inner + Outer Fault")

    st.divider()

    st.markdown("### Vibration recording input")

    uploaded_file = st.file_uploader(
        "Upload Paderborn MATLAB recording",
        type=["mat"],
        key="paderborn_fault_upload",
        help="Upload an original Paderborn .mat vibration recording.",
    )

    if uploaded_file is not None:

        st.success(
            f"Recording loaded: {uploaded_file.name}"
        )

        st.write(
            f"File size: "
            f"{uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        if st.button(
            "Diagnose Bearing Fault",
            type="primary",
            use_container_width=True,
        ):

            try:
                with st.spinner(
                    "Extracting vibration features and running "
                    "Random Forest fault classification..."
                ):

                    result = predict_fault(
                        file_bytes=uploaded_file.getvalue(),
                        filename=uploaded_file.name,
                    )

                st.success(
                    "Bearing fault diagnosis completed successfully."
                )

                render_fault_result(result)

            except Exception as exc:
                st.error(
                    f"Fault diagnosis failed: {exc}"
                )

    else:
        st.caption(
            "Waiting for a Paderborn .mat vibration recording."
        )


# ============================================================
# GLOBAL EXPLAINABLE AI PAGE
# ============================================================

elif page == "Explainable AI":

    render_section_header(
        "Explainable AI – Global Feature Importance",
        "Understand which sensor features influence the Random Forest "
        "Remaining Useful Life prediction model.",
    )

    st.info(
        "These global SHAP results summarize feature contributions "
        "across the evaluation data. They do not establish causal relationships."
    )

    try:
        response = explain_rul()

        if response:

            explanation = response.get(
                "explanation",
                response,
            )

            render_shap_explanations(
                explanation
            )

        else:
            st.error(
                "Unable to retrieve global SHAP explanations. "
                "Check whether the API is running."
            )

    except Exception as exc:
        st.error(
            f"Unable to display global SHAP results: {exc}"
        )


# ============================================================
# LIVE SHAP EXPLANATION PAGE
# ============================================================

elif page == "Live SHAP Explanation":

    render_section_header(
        "Live SHAP Explanation",
        "Explain an individual NASA FD001 Random Forest RUL prediction "
        "using SHAP feature contributions.",
    )

    st.info(
        "Upload one engine's cycle history. The explanation endpoint "
        "uses the Random Forest model and its matching feature pipeline."
    )

    uploaded_shap_file = st.file_uploader(
        "Upload NASA engine cycle CSV for explanation",
        type=["csv"],
        key="live_shap_csv_upload",
    )

    if uploaded_shap_file is not None:

        try:
            shap_sensor_df = pd.read_csv(
                uploaded_shap_file
            )

            shap_cycles = prepare_nasa_engine_history(
                shap_sensor_df
            )

            st.success(
                f"Loaded {len(shap_cycles)} engine cycles."
            )

            st.dataframe(
                shap_sensor_df.head(10),
                use_container_width=True,
            )

            if st.button(
                "Generate Live SHAP Explanation",
                type="primary",
                use_container_width=True,
            ):

                try:
                    with st.spinner(
                        "Generating prediction and SHAP explanation..."
                    ):

                        response = explain_rul(
                            engine_id=int(engine_id),
                            cycles=shap_cycles,
                        )

                    if response:
                        render_live_shap_result(response)
                    else:
                        st.error(
                            "Live SHAP explanation request failed. "
                            "Check the API and try again."
                        )

                except Exception as exc:
                    st.error(
                        f"SHAP explanation failed: {exc}"
                    )

        except Exception as exc:
            st.error(
                f"Unable to process the uploaded CSV: {exc}"
            )


# ============================================================
# LIVE INDUSTRIAL MONITORING PAGE
# ============================================================

elif page == "Live Industrial Monitoring":

    render_section_header(
        "Live Industrial Machine Monitoring",
        "Monitor incoming machine sensor readings from the industrial "
        "data ingestion API.",
    )

    st.info(
        "This dashboard currently displays readings sent by the local "
        "industrial simulator or API clients. MQTT and OPC UA modules "
        "are not yet connected to a live PLC or physical machine."
    )

    render_live_industrial_monitoring()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Industrial AI – Asset Health Intelligence | "
    "M.Sc. Data Science Project | "
    "NASA C-MAPSS FD001 and Paderborn Bearing Dataset"
)