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

model = pickle.load(open(os.path.join(base_path, "models", "model.pkl"), "rb"))
columns = pickle.load(open(os.path.join(base_path, "models", "columns.pkl"), "rb"))

model_price_map = pickle.load(open(os.path.join(base_path, "models", "model_price_map.pkl"), "rb"))
brand_price_map = pickle.load(open(os.path.join(base_path, "models", "brand_price_map.pkl"), "rb"))

df = pd.read_csv(os.path.join(base_path, "data", "car.csv"))

# ==============================
# Image Analysis Function
# ==============================

def analyze_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = np.mean(gray)

    score = 0

    if sharpness > 100:
        score += 5
    else:
        score -= 3

    if brightness > 100:
        score += 3
    else:
        score -= 2

    return score

# ==============================
# UI
# ==============================

st.title("🚗 Smart Car Price Prediction System")
st.write("Real-world price estimation using ML + Market Data")

st.sidebar.header("Enter Car Details")

brand = st.sidebar.text_input("Brand (e.g. Honda)")
model_name = st.sidebar.text_input("Model (e.g. Amaze, Civic)")

fuel = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])

km_driven = st.sidebar.number_input("KM Driven", min_value=0)
vehicle_age = st.sidebar.number_input("Vehicle Age", min_value=0)

mileage = st.sidebar.number_input("Mileage")
engine = st.sidebar.number_input("Engine (CC)")
max_power = st.sidebar.number_input("Max Power")
seats = st.sidebar.number_input("Seats", min_value=1)

# Image uploader
images = st.sidebar.file_uploader("Upload Car Images", accept_multiple_files=True)

# ==============================
# Prediction
# ==============================

if st.sidebar.button("Predict Price"):

    # Clean inputs
    brand = brand.lower()
    model_name = model_name.lower()

    # ==============================
    # Market values
    # ==============================

    model_avg = model_price_map.get(model_name)
    brand_avg = brand_price_map.get(brand)

    if model_avg is None:
        model_avg = df["selling_price"].median()

    if brand_avg is None:
        brand_avg = df["selling_price"].median()

    # ==============================
    # Create input_data (IMPORTANT)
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

    # ==============================
    # ML Prediction
    # ==============================

    prediction = model.predict(input_data)[0]

    # ==============================
    # Market Adjustment
    # ==============================

    final_price = (
        prediction * 0.5 +
        model_avg * 0.3 +
        brand_avg * 0.2
    )

    # ==============================
    # Real-world adjustments
    # ==============================

    if vehicle_age > 5:
        final_price *= 0.9

    if km_driven > 100000:
        final_price *= 0.85

    if km_driven < 30000:
        final_price *= 1.1

    # ==============================
    # Image Adjustment
    # ==============================

    condition_score = 0

    if images:
        scores = []
        for img in images:
            scores.append(analyze_image(img))

        condition_score = sum(scores) / len(scores)

    if condition_score > 5:
        final_price *= 1.1
    elif condition_score < 0:
        final_price *= 0.85

    # ==============================
    # Output
    # ==============================

    st.success(f"💰 Final Estimated Price: ₹{int(final_price)}")

    st.write("### 📊 Breakdown")
    st.write(f"ML Prediction: ₹{int(prediction)}")
    st.write(f"Model Market Price: ₹{int(model_avg)}")
    st.write(f"Brand Market Price: ₹{int(brand_avg)}")
    st.write(f"Condition Score: {round(condition_score, 2)}")