"""
CodeAlpha - Task 1: Credit Scoring Model
Predicts creditworthiness (good vs. bad credit risk) using classification
algorithms trained on financial history data.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def _make_synthetic_data(n=1000, seed=42):
    """Fallback dataset used only if fetch_openml has no internet access.
    Mimics the same kind of financial features as the German Credit dataset.
    """
    rng = np.random.default_rng(seed)
    income = rng.normal(50000, 20000, n).clip(10000, 200000)
    debts = rng.normal(15000, 10000, n).clip(0, 100000)
    credit_amount = rng.normal(3000, 2000, n).clip(200, 20000)
    duration_months = rng.integers(6, 72, n)
    age = rng.integers(19, 75, n)
    existing_credits = rng.integers(1, 4, n)
    late_payments = rng.poisson(1.2, n)
    employment_years = rng.integers(0, 30, n)

    # Simple risk score to derive a realistic-ish target
    risk_score = (
        -0.00002 * income
        + 0.00008 * debts
        + 0.0003 * credit_amount
        + 0.35 * late_payments
        - 0.05 * employment_years
        + rng.normal(0, 1, n)
    )
    y = (risk_score > np.median(risk_score)).astype(int)  # 1 = bad risk, 0 = good risk

    X = pd.DataFrame({
        "income": income,
        "debts": debts,
        "credit_amount": credit_amount,
        "duration_months": duration_months,
        "age": age,
        "existing_credits": existing_credits,
        "late_payments": late_payments,
        "employment_years": employment_years,
    })
    return X, pd.Series(y, name="bad_risk")


def load_data():
    """Load the German Credit dataset from OpenML. Falls back to a
    synthetic dataset if there's no internet connection.
    """
    try:
        data = fetch_openml(name="credit-g", version=1, as_frame=True, parser="auto")
        X = data.data.copy()
        # target: 'good' / 'bad' -> 1 = bad risk, 0 = good risk
        y = (data.target == "bad").astype(int)
        y.name = "bad_risk"

        # Encode categorical columns
        for col in X.select_dtypes(include=["category", "object"]).columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

        print("Loaded German Credit dataset from OpenML.")
        return X, y
    except Exception as e:
        print(f"Could not fetch OpenML dataset ({e}).")
        print("Falling back to synthetic credit dataset instead.")
        return _make_synthetic_data()


def explore_data(X, y):
    print("Dataset shape:", X.shape)
    print("\nClass balance (1 = bad credit risk, 0 = good credit risk):")
    print(y.value_counts())
    print("\nFirst 5 rows:")
    print(X.head())

    plt.figure(figsize=(12, 10))
    sns.heatmap(X.corr(), cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "correlation_heatmap.png"))
    plt.close()
    print(f"\nSaved correlation heatmap to {MODELS_DIR}/correlation_heatmap.png")


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    return {"name": name, "model": model, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": auc}


def main():
    X, y = load_data()
    explore_data(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        results.append(evaluate_model(name, model, X_test_scaled, y_test))

    best = max(results, key=lambda r: r["f1"])
    print(f"\n=== Best model: {best['name']} (F1={best['f1']:.4f}) ===")

    joblib.dump(best["model"], os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(list(X.columns), os.path.join(MODELS_DIR, "feature_names.pkl"))
    print(f"Saved best model + scaler to {MODELS_DIR}/")

    y_pred_best = best["model"].predict(X_test_scaled)
    print("\nFull classification report for best model:")
    print(classification_report(y_test, y_pred_best, target_names=["good risk", "bad risk"]))


if __name__ == "__main__":
    main()
