"""
app.py
------
Interactive prediction interface for the Customer Churn Prediction model.

Run with:
    streamlit run app/app.py

Make sure you have already trained the model (python src/train.py) so that
models/churn_model.pkl, scaler.pkl, encoders.pkl, feature_names.pkl exist.

Author: Tushar Siddharatha (Kinetrexa AI & ML Internship - Task 2)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# so we can import from the src/ folder no matter where streamlit is launched from
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "churn_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    best_model_name = joblib.load(os.path.join(MODELS_DIR, "best_model_name.pkl"))
    return model, scaler, encoders, feature_names, best_model_name


st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")
st.title("📉 Customer Churn Prediction")
st.write(
    "Fill in a customer's details below and the model will estimate the "
    "probability that they churn (cancel their service)."
)

try:
    model, scaler, encoders, feature_names, best_model_name = load_artifacts()
except FileNotFoundError:
    st.error(
        "No trained model found. Run `python src/train.py` first to train "
        "and save the model, then restart this app."
    )
    st.stop()

st.caption(f"Currently loaded model: **{best_model_name}**")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months with company)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

with col2:
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=840.0, step=1.0)

raw_input = {
    "gender": gender,
    "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}


def encode_input(raw_input, encoders, feature_names):
    """Turn the raw form values into the same encoded format the model was trained on."""
    row = {}
    for col in feature_names:
        val = raw_input[col]
        if col in encoders:  # categorical column -> use the fitted LabelEncoder
            le = encoders[col]
            val = le.transform([val])[0]
        row[col] = val
    return pd.DataFrame([row])[feature_names]


if st.button("Predict Churn"):
    X_input = encode_input(raw_input, encoders, feature_names)

    if best_model_name == "Logistic Regression":
        X_input = scaler.transform(X_input)

    prediction = model.predict(X_input)[0]
    probability = model.predict_proba(X_input)[0][1]

    st.subheader("Result")
    if prediction == 1:
        st.error(f"⚠️ This customer is likely to CHURN — probability: {probability:.1%}")
    else:
        st.success(f"✅ This customer is likely to STAY — churn probability: {probability:.1%}")

    st.progress(min(int(probability * 100), 100))
