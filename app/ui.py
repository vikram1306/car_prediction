import streamlit as st

# ---------------- STYLES ----------------
def apply_styles():
    st.markdown("""
    <style>
    .main-title {
        font-size: 42px;
        font-weight: bold;
        color: #00C9A7;
    }

    .card {
        background-color: #1c1f26;
        padding: 20px;
        border-radius: 15px;
        margin-top: 20px;
        text-align: center;
    }

    .base-card {
        background-color: #2a2f3a;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
    }

    .pred-card {
        background-color: #1c1f26;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)


# ---------------- HEADER ----------------
def header():
    st.markdown(
        '<div class="main-title">🚗 Smart Car Price Predictor</div>',
        unsafe_allow_html=True
    )
    st.caption("Real-world price estimation using ML + Market Intelligence")


# ---------------- BASE VS PREDICTED ----------------
def show_price_comparison(base_price, predicted_price):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class="base-card">
            <h3>📊 Base Market Price</h3>
            <h2>₹ {int(base_price):,}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="pred-card">
            <h3>💰 Predicted Price</h3>
            <h2 style="color:#00C9A7;">₹ {int(predicted_price):,}</h2>
        </div>
        """, unsafe_allow_html=True)

    # Optional difference display
    diff = predicted_price - base_price
    color = "green" if diff >= 0 else "red"

    st.markdown(f"""
    <div class="card">
        <h4>📈 Price Difference</h4>
        <h3 style="color:{color};">
            ₹ {int(diff):,}
        </h3>
    </div>
    """, unsafe_allow_html=True)


# ---------------- MODEL COMPARISON ----------------
def show_model_comparison(lr, rf, xgb):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Linear Regression", f"₹{int(lr):,}")

    with col2:
        st.metric("Random Forest", f"₹{int(rf):,}")

    with col3:
        st.metric("XGBoost", f"₹{int(xgb):,}")