"""
train.py
--------
Trains and evaluates classification models for Customer Churn Prediction,
then saves the best-performing model to disk.

Models compared:
    1. Logistic Regression   (simple, interpretable baseline)
    2. Random Forest         (usually stronger on this kind of tabular data)

Run this file directly to retrain everything from scratch:
    python src/train.py

Author: Tushar Siddharatha (Kinetrexa AI & ML Internship - Task 2)
"""

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from preprocess import load_and_prepare

RANDOM_STATE = 42
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")


def train_and_evaluate(data_path="data/Telco-Customer-Churn.csv"):
    print("Loading and preprocessing data...")
    df, encoders = load_and_prepare(data_path)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    feature_names = list(X.columns)

    # 80/20 train-test split, stratified so churn ratio stays balanced in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Scale features - helps Logistic Regression converge properly.
    # Random Forest doesn't need it, but scaling doesn't hurt tree models either.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # ---------------- Model 1: Logistic Regression ----------------
    print("\nTraining Logistic Regression...")
    log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
    log_reg.fit(X_train_scaled, y_train)
    y_pred_lr = log_reg.predict(X_test_scaled)
    y_proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

    results["Logistic Regression"] = {
        "model": log_reg,
        "accuracy": accuracy_score(y_test, y_pred_lr),
        "precision": precision_score(y_test, y_pred_lr),
        "recall": recall_score(y_test, y_pred_lr),
        "f1": f1_score(y_test, y_pred_lr),
        "roc_auc": roc_auc_score(y_test, y_proba_lr),
        "y_pred": y_pred_lr,
        "confusion_matrix": confusion_matrix(y_test, y_pred_lr),
        "report": classification_report(y_test, y_pred_lr),
        "needs_scaling": True,
    }

    # ---------------- Model 2: Random Forest ----------------
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)  # tree models don't need scaled input
    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]

    results["Random Forest"] = {
        "model": rf,
        "accuracy": accuracy_score(y_test, y_pred_rf),
        "precision": precision_score(y_test, y_pred_rf),
        "recall": recall_score(y_test, y_pred_rf),
        "f1": f1_score(y_test, y_pred_rf),
        "roc_auc": roc_auc_score(y_test, y_proba_rf),
        "y_pred": y_pred_rf,
        "confusion_matrix": confusion_matrix(y_test, y_pred_rf),
        "report": classification_report(y_test, y_pred_rf),
        "needs_scaling": False,
    }

    # ---------------- Pick the best model (by ROC-AUC) ----------------
    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    best = results[best_name]
    print(f"\nBest model: {best_name} (ROC-AUC = {best['roc_auc']:.4f})")

    # ---------------- Feature importance (only meaningful for the RF) ----------------
    feature_importance = None
    if best_name == "Random Forest":
        feature_importance = pd.Series(
            best["model"].feature_importances_, index=feature_names
        ).sort_values(ascending=False)

    # ---------------- Save artifacts ----------------
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    joblib.dump(best["model"], os.path.join(MODELS_DIR, "churn_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))
    joblib.dump(feature_names, os.path.join(MODELS_DIR, "feature_names.pkl"))
    joblib.dump(best_name, os.path.join(MODELS_DIR, "best_model_name.pkl"))

    print(f"\nSaved trained model + preprocessing objects to '{MODELS_DIR}/'")

    _write_report(results, best_name, feature_importance)

    return results, best_name


def _write_report(results, best_name, feature_importance):
    """Write a human-readable evaluation report comparing both models."""
    lines = []
    lines.append("# Model Evaluation Report — Customer Churn Prediction\n")
    lines.append("Dataset: Telco Customer Churn (7,043 customers, 20 features)")
    lines.append("Source: https://github.com/IBM/telco-customer-churn-on-icp4d\n")
    lines.append("Train/Test split: 80% / 20% (stratified on churn label)\n")
    lines.append("## Model Comparison\n")
    lines.append("| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |")
    lines.append("|---|---|---|---|---|---|")
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['accuracy']:.3f} | {r['precision']:.3f} | "
            f"{r['recall']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} |"
        )

    lines.append(f"\n**Selected model: {best_name}** (highest ROC-AUC on the test set)\n")

    for name, r in results.items():
        lines.append(f"\n## {name} — Confusion Matrix\n")
        cm = r["confusion_matrix"]
        lines.append("```")
        lines.append(f"                Predicted No   Predicted Yes")
        lines.append(f"Actual No       {cm[0][0]:<14} {cm[0][1]}")
        lines.append(f"Actual Yes      {cm[1][0]:<14} {cm[1][1]}")
        lines.append("```")
        lines.append(f"\n### {name} — Classification Report\n")
        lines.append("```")
        lines.append(r["report"])
        lines.append("```")

    if feature_importance is not None:
        lines.append("\n## Top 10 Most Important Features (Random Forest)\n")
        lines.append("| Feature | Importance |")
        lines.append("|---|---|")
        for feat, imp in feature_importance.head(10).items():
            lines.append(f"| {feat} | {imp:.4f} |")

    lines.append(
        "\n## Notes\n"
        "- 'Churn' is imbalanced in the raw data (~26.5% churn, ~73.5% no-churn), "
        "so `class_weight='balanced'` was used for both models instead of naive resampling.\n"
        "- Recall on the churn (Yes) class matters most in this business problem — missing "
        "a customer who is about to leave is more costly than a false alarm.\n"
    )

    report_path = os.path.join(REPORTS_DIR, "model_evaluation_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))

    print(f"Evaluation report written to '{report_path}'")


if __name__ == "__main__":
    train_and_evaluate()
