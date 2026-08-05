"""
predict_cli.py
--------------
A lightweight, no-extra-dependencies way to test the trained model from the
terminal, without needing Streamlit. Good for a quick sanity check.

Run with:
    python src/predict_cli.py

Author: Tushar Siddharatha (Kinetrexa AI & ML Internship - Task 2)
"""

import os
import joblib
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "churn_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    best_model_name = joblib.load(os.path.join(MODELS_DIR, "best_model_name.pkl"))
    return model, scaler, encoders, feature_names, best_model_name


def ask(prompt, options=None):
    while True:
        val = input(f"{prompt}{' ' + str(options) if options else ''}: ").strip()
        if options is None or val in options:
            return val
        print(f"Please enter one of: {options}")


def main():
    model, scaler, encoders, feature_names, best_model_name = load_artifacts()
    print(f"Loaded model: {best_model_name}\n")
    print("Enter customer details (press Enter to use a sample/demo customer):\n")

    # A ready-made example so you can just hit Enter through everything to test quickly
    sample = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 425.0,
    }

    use_sample = input("Use the built-in sample customer? (y/n): ").strip().lower()

    if use_sample == "y":
        raw_input = sample
    else:
        raw_input = {
            "gender": ask("Gender", ["Female", "Male"]),
            "SeniorCitizen": 1 if ask("Senior Citizen", ["Yes", "No"]) == "Yes" else 0,
            "Partner": ask("Has Partner", ["Yes", "No"]),
            "Dependents": ask("Has Dependents", ["Yes", "No"]),
            "tenure": int(ask("Tenure in months (0-72)")),
            "PhoneService": ask("Phone Service", ["Yes", "No"]),
            "MultipleLines": ask("Multiple Lines", ["Yes", "No", "No phone service"]),
            "InternetService": ask("Internet Service", ["DSL", "Fiber optic", "No"]),
            "OnlineSecurity": ask("Online Security", ["Yes", "No", "No internet service"]),
            "OnlineBackup": ask("Online Backup", ["Yes", "No", "No internet service"]),
            "DeviceProtection": ask("Device Protection", ["Yes", "No", "No internet service"]),
            "TechSupport": ask("Tech Support", ["Yes", "No", "No internet service"]),
            "StreamingTV": ask("Streaming TV", ["Yes", "No", "No internet service"]),
            "StreamingMovies": ask("Streaming Movies", ["Yes", "No", "No internet service"]),
            "Contract": ask("Contract", ["Month-to-month", "One year", "Two year"]),
            "PaperlessBilling": ask("Paperless Billing", ["Yes", "No"]),
            "PaymentMethod": ask(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            ),
            "MonthlyCharges": float(ask("Monthly Charges ($)")),
            "TotalCharges": float(ask("Total Charges ($)")),
        }

    row = {}
    for col in feature_names:
        val = raw_input[col]
        if col in encoders:
            val = encoders[col].transform([val])[0]
        row[col] = val
    X_input = pd.DataFrame([row])[feature_names]

    if best_model_name == "Logistic Regression":
        X_input = scaler.transform(X_input)

    prediction = model.predict(X_input)[0]
    probability = model.predict_proba(X_input)[0][1]

    print("\n--- Result ---")
    if prediction == 1:
        print(f"⚠️  Prediction: LIKELY TO CHURN  (probability: {probability:.1%})")
    else:
        print(f"✅ Prediction: LIKELY TO STAY   (churn probability: {probability:.1%})")


if __name__ == "__main__":
    main()
