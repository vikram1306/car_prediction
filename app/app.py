import streamlit as st
import pandas as pd
import os

from ui import apply_styles, header, show_price_comparison, show_model_comparison
from predict import predict_price, model_specs
from utils import analyze_image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load data (FIXED PATH)
df = pd.read_csv(os.path.join(BASE_DIR, "data", "car.csv"))

df["brand"] = df["brand"].str.title()
df["model"] = df["model"].str.title()

# Brand → Model mapping
brand_model_map = {
    b: sorted(df[df["brand"] == b]["model"].unique())
    for b in df["brand"].unique()
}

apply_styles()
header()

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Brand", sorted(df["brand"].unique()))
    fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG"])

with col2:
    model = st.selectbox("Model", brand_model_map.get(brand, []))
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

km = st.number_input("KM Driven", min_value=0)
vehicle_age = st.number_input("Vehicle Age", min_value=0)

# Auto-fill specs
model_lower = model.lower()
specs = model_specs.get(model_lower, {})

mileage = st.number_input("Mileage", value=float(specs.get("mileage", 20)))
engine = st.number_input("Engine", value=float(specs.get("engine", 1200)))
max_power = st.number_input("Max Power", value=float(specs.get("max_power", 80)))

seats = st.number_input("Seats", value=5)

images = st.file_uploader("Upload Images", accept_multiple_files=True)

if st.button("🚀 Predict Price"):

    inputs = {
        "brand": brand,
        "model": model,
        "km": km,
        "vehicle_age": vehicle_age,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats
    }

    price, lr, rf, xgb, base_price = predict_price(inputs, images, analyze_image)

    show_price_comparison(base_price, price)
    show_model_comparison(lr, rf, xgb)