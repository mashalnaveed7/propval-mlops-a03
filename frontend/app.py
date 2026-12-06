import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 30

st.set_page_config(
    page_title="PropVal | Property Value Prediction",
    page_icon="",
    layout="wide"
)

st.title("PropVal - Property Value Prediction")
st.caption("California Housing ML Prediction Dashboard")

def api_get(endpoint):
    return requests.get(
        f"{API_BASE_URL}{endpoint}",
        timeout=REQUEST_TIMEOUT
    )

def api_post(endpoint, payload=None):
    return requests.post(
        f"{API_BASE_URL}{endpoint}",
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

# API connection status
try:
    health = api_get("/health")
    health.raise_for_status()
    health_data = health.json()
    st.success(
        f"API Connected | Model Version: {health_data.get('model_version', 'Unknown')}"
    )
except requests.RequestException as error:
    st.error(f"Cannot connect to FastAPI: {error}")
    st.info("Start FastAPI on http://127.0.0.1:8000")
    st.stop()

st.divider()

# Prediction form
st.header("Property Details")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        med_inc = st.number_input("Median Income (MedInc)", min_value=0.01, value=5.5)
        house_age = st.number_input("House Age", min_value=0.0, value=25.0)
        ave_rooms = st.number_input("Average Rooms", min_value=0.01, value=6.0)
        ave_bedrms = st.number_input("Average Bedrooms", min_value=0.01, value=1.2)

    with col2:
        population = st.number_input("Population", min_value=0.01, value=1000.0)
        ave_occup = st.number_input("Average Occupancy", min_value=0.01, value=3.0)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.5, value=34.05)
        longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-118.25)

    submitted = st.form_submit_button("Predict Property Value", type="primary")

if submitted:
    payload = {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }

    try:
        with st.spinner("Generating prediction..."):
            response = api_post("/predict", payload)

        if response.status_code == 200:
            result = response.json()
            st.success("Prediction generated successfully!")

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Value", f"${result['prediction']:.4f} (100k USD)")
            c2.metric("Model Version", result["model_version"])
            c3.metric("Latency", f"{result['latency_ms']:.2f} ms")
        else:
            st.error(f"API Error ({response.status_code})")
            st.json(response.json())

    except requests.RequestException as error:
        st.error(f"Prediction request failed: {error}")

st.divider()

# Model information and monitoring cards
st.header("Model and Batch Monitoring")

info_col, stats_col = st.columns(2)

with info_col:
    st.subheader("Champion Model")
    try:
        info_response = api_get("/model/info")
        info_response.raise_for_status()
        info = info_response.json()

        st.write("**Version:**", info.get("model_version", "N/A"))
        st.write("**Model Family:**", info.get("model_family", "N/A"))
        st.write("**Features:**", len(info.get("feature_names", [])))

        metrics = {
            key: info[key]
            for key in ["r2", "rmse", "mae"]
            if key in info
        }
        if metrics:
            st.json(metrics)

    except requests.RequestException as error:
        st.error(f"Model information unavailable: {error}")

with stats_col:
    st.subheader("Airflow Batch Statistics")
    try:
        stats_response = api_get("/stats")
        stats_response.raise_for_status()
        stats = stats_response.json()

        if stats.get("available"):
            st.metric("Records Scored", stats.get("record_count", 0))
            st.metric("Mean Prediction", f"{stats.get('mean_prediction', 0):.4f}")
            st.metric("Extreme Predictions", stats.get("extreme_prediction_count", 0))
            st.write("**Batch Model Version:**", stats.get("model_version", "N/A"))
            st.write("**Generated At:**", stats.get("generated_at", "N/A"))
        else:
            st.warning(stats.get("message", "No batch statistics available."))

    except requests.RequestException as error:
        st.error(f"Batch statistics unavailable: {error}")

st.divider()

# Live model reload
st.header("Model Management")

if st.button("Reload Champion Model"):
    try:
        with st.spinner("Reloading champion model..."):
            reload_response = api_post("/model/reload")

        if reload_response.status_code == 200:
            reload_data = reload_response.json()
            st.success(
                f"Model reloaded successfully! Version: {reload_data.get('model_version')}"
            )
            st.rerun()
        else:
            st.error(f"Reload failed ({reload_response.status_code})")
            st.json(reload_response.json())

    except requests.RequestException as error:
        st.error(f"Model reload request failed: {error}")

st.caption("PropVal MLOps Assignment 03 | FastAPI + Streamlit")
