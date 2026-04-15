import streamlit as st
import pandas as pd
import pickle
import os
import cv2
import numpy as np

# ==============================
# Load Files
# ==============================

base_path = os.path.dirname(os.path.dirname(__file__))

rf_model = pickle.load(open(os.path.join(base_path, "models", "model.pkl"), "rb"))
lr_model = pickle.load(open(os.path.join(base_path, "models", "lr_model.pkl"), "rb"))
xgb_model = pickle.load(open(os.path.join(base_path, "models", "xgb_model.pkl"), "rb"))

columns = pickle.load(open(os.path.join(base_path, "models", "columns.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(base_path, "models", "scaler.pkl"), "rb"))

model_price_map = pickle.load(open(os.path.join(base_path, "models", "model_price_map.pkl"), "rb"))
brand_price_map = pickle.load(open(os.path.join(base_path, "models", "brand_price_map.pkl"), "rb"))
model_specs = pickle.load(open(os.path.join(base_path, "models", "model_specs.pkl"), "rb"))

df = pd.read_csv(os.path.join(base_path, "data", "car.csv"))

df["brand"] = df["brand"].str.title()
df["model"] = df["model"].str.title()

# ==============================
# Brand → Model Mapping
# ==============================

brand_model_map = {}
for b in df["brand"].unique():
    brand_model_map[b] = sorted(df[df["brand"] == b]["model"].unique())

# ==============================
# Image Analysis
# ==============================

def analyze_image(uploaded_file):
    try:
        uploaded_file.seek(0)
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return 0

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(gray)

        score = 0
        score += 5 if sharpness > 100 else -3
        score += 3 if brightness > 100 else -2

        return score
    except:
        return 0

# ==============================
# UI
# ==============================

st.title("🚗 Smart Car Price Prediction System")
st.write("ML + Market + Feature-Based Pricing")

st.sidebar.header("Enter Car Details")

brand = st.sidebar.selectbox("Brand", sorted(df["brand"].unique()))
model_name = st.sidebar.selectbox("Model", brand_model_map.get(brand, []))

fuel = st.sidebar.selectbox("Fuel", ["Petrol", "Diesel", "CNG"])
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])

km_driven = st.sidebar.number_input("KM Driven", min_value=0)
vehicle_age = st.sidebar.number_input("Vehicle Age", min_value=0)

# ==============================
# 🔥 SESSION STATE INIT
# ==============================

if "last_model" not in st.session_state:
    st.session_state.last_model = None

# ==============================
# 🔥 AUTO-FILL MODEL SPECS (FIXED)
# ==============================

model_lower = model_name.lower()
specs = model_specs.get(model_lower, {})

default_mileage = float(specs.get("mileage", 20))
default_engine = float(specs.get("engine", 1200))
default_power = float(specs.get("max_power", 80))

# Detect model change
if st.session_state.last_model != model_name:
    st.session_state.mileage = default_mileage
    st.session_state.engine = default_engine
    st.session_state.max_power = default_power
    st.session_state.last_model = model_name

# Inputs using session state
mileage = st.sidebar.number_input(
    "Mileage",
    value=st.session_state.get("mileage", default_mileage)
)

engine = st.sidebar.number_input(
    "Engine",
    value=st.session_state.get("engine", default_engine)
)

max_power = st.sidebar.number_input(
    "Max Power",
    value=st.session_state.get("max_power", default_power)
)

seats = st.sidebar.number_input("Seats", min_value=1, value=5)

images = st.sidebar.file_uploader("Upload Images", accept_multiple_files=True)

# ==============================
# Prediction
# ==============================

if st.sidebar.button("Predict Price"):

    brand_lower = brand.lower()

    # Market values
    model_avg = model_price_map.get(model_lower, df["selling_price"].median())
    brand_avg = brand_price_map.get(brand_lower, df["selling_price"].median())

    # ==============================
    # MODEL-BASED PRICING
    # ==============================

    price = model_avg

    if default_mileage != 0:
        price *= (1 + (mileage - default_mileage) / default_mileage * 0.1)

    if default_power != 0:
        price *= (1 + (max_power - default_power) / default_power * 0.15)

    if default_engine != 0:
        price *= (1 + (engine - default_engine) / default_engine * 0.1)

    # Limits
    price = max(price, model_avg * 0.7)
    price = min(price, model_avg * 1.3)

    # Depreciation
    depreciation = 0.05 * vehicle_age
    price *= max(0.5, (1 - depreciation))

    # Usage
    if km_driven > 100000:
        price *= 0.85
    elif km_driven < 30000:
        price *= 1.05

    # ==============================
    # Image condition
    # ==============================

    condition_score = 0
    if images:
        scores = [analyze_image(img) for img in images]
        condition_score = sum(scores) / len(scores)

    if condition_score > 5:
        price *= 1.08
    elif condition_score < 0:
        price *= 0.9

    # ==============================
    # ML Predictions (SYNCED)
    # ==============================

    input_data = pd.DataFrame([0]*len(columns)).T
    input_data.columns = columns

    input_data["km_driven"] = km_driven
    input_data["vehicle_age"] = vehicle_age
    input_data["mileage"] = mileage
    input_data["engine"] = engine
    input_data["max_power"] = max_power
    input_data["seats"] = seats

    input_data["model_avg_price"] = model_avg
    input_data["brand_avg_price"] = brand_avg

    car_age = vehicle_age if vehicle_age != 0 else 1
    input_data["car_age"] = car_age
    input_data["usage_intensity"] = km_driven / car_age
    input_data["power_to_engine"] = max_power / engine if engine != 0 else 0

    # Encoding
    fuel_col = "fuel_type_" + fuel
    trans_col = "transmission_type_" + transmission

    if fuel_col in input_data.columns:
        input_data[fuel_col] = 1
    if trans_col in input_data.columns:
        input_data[trans_col] = 1

    # Ensure column order
    input_data = input_data[columns]

    # Linear Regression (scaled)
    input_scaled = scaler.transform(input_data)
    lr_pred = lr_model.predict(input_scaled)[0]

    # Random Forest
    rf_pred = rf_model.predict(input_data)[0]

    # XGBoost
    xgb_pred = xgb_model.predict(input_data)[0]

    # Clamp LR
    lr_pred = min(lr_pred, model_avg * 1.5)
    lr_pred = max(lr_pred, model_avg * 0.5)

    # ==============================
    # OUTPUT
    # ==============================

    st.success(f"💰 Final Estimated Price: ₹{int(price)}")

    st.write("## 📊 Model-Based Breakdown")
    st.write(f"Base Model Price: ₹{int(model_avg)}")
    st.write(f"Condition Score: {round(condition_score, 2)}")

    st.write("## 🤖 ML Model Comparison")
    st.write(f"Linear Regression: ₹{int(lr_pred)}")
    st.write(f"Random Forest: ₹{int(rf_pred)}")
    st.write(f"XGBoost: ₹{int(xgb_pred)}")