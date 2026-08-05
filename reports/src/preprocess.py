"""
preprocess.py
--------------
Handles loading and cleaning of the Telco Customer Churn dataset.

Dataset source (downloaded from GitHub):
https://github.com/IBM/telco-customer-churn-on-icp4d
(raw file: data/Telco-Customer-Churn.csv)

Author: Tushar Siddharatha (Kinetrexa AI & ML Internship - Task 2)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def load_data(path="data/Telco-Customer-Churn.csv"):
    """Load the raw CSV file into a pandas DataFrame."""
    df = pd.read_csv(path)
    return df


def clean_data(df):
    """
    Clean the raw dataframe:
    - drop customerID (not useful for prediction)
    - fix TotalCharges (a few rows have blank strings instead of numbers)
    - handle missing values
    """
    df = df.copy()

    # customerID is just an identifier, not a predictive feature
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges is read as an object because ~11 rows contain a blank
    # string (" ") instead of a number. Convert and fix that.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Those blank TotalCharges rows are all customers with tenure == 0
    # (i.e. brand new customers who haven't been billed yet).
    # Fill them with 0 instead of dropping the rows.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    return df


def encode_features(df, target_col="Churn"):
    """
    Encode categorical columns using Label Encoding.
    Returns the encoded dataframe and a dict of fitted encoders
    (so the same encoding can be reused later for new/unseen data
    in the prediction interface).
    """
    df = df.copy()
    encoders = {}

    # Target column: Yes/No -> 1/0
    target_encoder = LabelEncoder()
    df[target_col] = target_encoder.fit_transform(df[target_col])
    encoders[target_col] = target_encoder

    categorical_cols = df.select_dtypes(include="object").columns

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    return df, encoders


def load_and_prepare(path="data/Telco-Customer-Churn.csv", target_col="Churn"):
    """Convenience function: load -> clean -> encode in one go."""
    df = load_data(path)
    df = clean_data(df)
    df, encoders = encode_features(df, target_col=target_col)
    return df, encoders


if __name__ == "__main__":
    # Quick manual check when running this file directly
    data, enc = load_and_prepare()
    print("Shape after cleaning + encoding:", data.shape)
    print(data.head())
    print("\nChurn value counts:\n", data["Churn"].value_counts())
