import pickle
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load models
rf_model = pickle.load(open(os.path.join(BASE_DIR, "models", "model.pkl"), "rb"))
lr_model = pickle.load(open(os.path.join(BASE_DIR, "models", "lr_model.pkl"), "rb"))
xgb_model = pickle.load(open(os.path.join(BASE_DIR, "models", "xgb_model.pkl"), "rb"))

columns = pickle.load(open(os.path.join(BASE_DIR, "models", "columns.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "models", "scaler.pkl"), "rb"))

model_price_map = pickle.load(open(os.path.join(BASE_DIR, "models", "model_price_map.pkl"), "rb"))
brand_price_map = pickle.load(open(os.path.join(BASE_DIR, "models", "brand_price_map.pkl"), "rb"))
model_specs = pickle.load(open(os.path.join(BASE_DIR, "models", "model_specs.pkl"), "rb"))
feature_means = pickle.load(open(os.path.join(BASE_DIR, "models", "feature_means.pkl"), "rb"))


def predict_price(inputs, images, analyze_image):

    model_lower = inputs["model"].lower()
    brand_lower = inputs["brand"].lower()

    model_avg = model_price_map.get(model_lower, 500000)
    brand_avg = brand_price_map.get(brand_lower, 500000)

    specs = model_specs.get(model_lower, {})

    default_mileage = float(specs.get("mileage", inputs["mileage"]))
    default_engine = float(specs.get("engine", inputs["engine"]))
    default_power = float(specs.get("max_power", inputs["max_power"]))

    # Base price
    price = model_avg

    # Feature adjustments
    price *= (1 + (inputs["mileage"] - default_mileage) / default_mileage * 0.1)
    price *= (1 + (inputs["max_power"] - default_power) / default_power * 0.15)
    price *= (1 + (inputs["engine"] - default_engine) / default_engine * 0.1)

    # Clamp
    price = max(price, model_avg * 0.7)
    price = min(price, model_avg * 1.3)

    # Depreciation
    price *= max(0.5, (1 - 0.05 * inputs["vehicle_age"]))

    # Usage
    if inputs["km"] > 100000:
        price *= 0.85
    elif inputs["km"] < 30000:
        price *= 1.05

    # Image scoring
    condition_score = 0
    if images:
        scores = [analyze_image(img) for img in images]
        condition_score = sum(scores) / len(scores)

    if condition_score > 5:
        price *= 1.08
    elif condition_score < 0:
        price *= 0.9

    # ML input
    # Start with realistic defaults instead of zeros
    input_df = pd.DataFrame([feature_means])

# Ensure correct column order
    input_df = input_df[columns]

    input_df["km_driven"] = inputs["km"]
    input_df["vehicle_age"] = inputs["vehicle_age"]
    input_df["mileage"] = inputs["mileage"]
    input_df["engine"] = inputs["engine"]
    input_df["max_power"] = inputs["max_power"]
    input_df["seats"] = inputs["seats"]

    input_df["model_avg_price"] = model_avg
    input_df["brand_avg_price"] = brand_avg

    input_df = input_df[columns]

    lr_pred = lr_model.predict(scaler.transform(input_df))[0]

# ✅ FIX: prevent negative / unrealistic values
    lr_pred = max(lr_pred, 0)
    rf_pred = rf_model.predict(input_df)[0]
    xgb_pred = xgb_model.predict(input_df)[0]

    return price, lr_pred, rf_pred, xgb_pred, model_avg