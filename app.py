import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model
model = joblib.load("rf_tuned_model.pkl")

st.set_page_config(page_title="Accident Risk Predictor", page_icon="🚗", layout="centered")
st.title("🚗 Road Accident Risk Predictor")
st.markdown("Fill in the road and environmental details to predict the number of reported accidents.")

# Input form
col1, col2 = st.columns(2)

with col1:
    road_type = st.selectbox("Road Type", ["highway", "urban", "rural"])
    num_lanes = st.slider("Number of Lanes", 1, 6, 2)
    curvature = st.slider("Curvature (0.0 - 1.0)", 0.0, 1.0, 0.5, step=0.01)
    speed_limit = st.selectbox("Speed Limit (km/h)", [25, 35, 45, 55, 65, 70, 80])
    lighting = st.selectbox("Lighting", ["daylight", "dim", "night"])

with col2:
    weather = st.selectbox("Weather", ["clear", "foggy", "rainy"])
    time_of_day = st.selectbox("Time of Day", ["morning", "afternoon", "evening"])
    road_signs_present = st.checkbox("Road Signs Present", value=True)
    public_road = st.checkbox("Public Road", value=True)
    holiday = st.checkbox("Holiday", value=False)
    school_season = st.checkbox("School Season", value=False)

def build_features(road_type, num_lanes, curvature, speed_limit, lighting,
                   weather, time_of_day, road_signs_present, public_road, holiday, school_season):
    features = {
        "num_lanes": num_lanes,
        "curvature": curvature,
        "speed_limit": speed_limit,
        "road_signs_present": int(road_signs_present),
        "public_road": int(public_road),
        "holiday": int(holiday),
        "school_season": int(school_season),
        "road_type_rural": int(road_type == "rural"),
        "road_type_urban": int(road_type == "urban"),
        "lighting_dim": int(lighting == "dim"),
        "lighting_night": int(lighting == "night"),
        "weather_foggy": int(weather == "foggy"),
        "weather_rainy": int(weather == "rainy"),
        "time_of_day_evening": int(time_of_day == "evening"),
        "time_of_day_morning": int(time_of_day == "morning"),
    }
    return pd.DataFrame([features])

if st.button("🔍 Predict Accidents", use_container_width=True):
    input_df = build_features(
        road_type, num_lanes, curvature, speed_limit, lighting,
        weather, time_of_day, road_signs_present, public_road, holiday, school_season
    )

    prediction = model.predict(input_df)[0]
    rounded = round(prediction, 2)

    st.markdown("---")
    st.subheader("📊 Prediction Result")

    if prediction < 1:
        risk_level, color = "Low Risk 🟢", "green"
    elif prediction < 2:
        risk_level, color = "Medium Risk 🟡", "orange"
    else:
        risk_level, color = "High Risk 🔴", "red"

    st.metric(label="Predicted Number of Accidents", value=rounded)
    st.markdown(f"**Risk Level:** :{color}[{risk_level}]")
