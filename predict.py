"""
Load the trained credit scoring model and predict on sample records.
Run train.py first to generate models/best_model.pkl, scaler.pkl, feature_names.pkl
"""

import os
import joblib
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def main():
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    features_path = os.path.join(MODELS_DIR, "feature_names.pkl")

    if not os.path.exists(model_path):
        print("No trained model found. Run `python src/train.py` first.")
        return

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)

    print(f"Model expects {len(feature_names)} features:")
    print(feature_names)

    # NOTE: Replace this with real applicant data matching feature_names order.
    # This is just a placeholder example using the mean of a random normal
    # distribution as a stand-in — edit values before using for real predictions.
    sample = np.random.default_rng(0).normal(0, 1, (1, len(feature_names)))
    sample_scaled = scaler.transform(sample)  # already "scaled-like" for demo

    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0][1]

    label = "BAD credit risk" if prediction == 1 else "GOOD credit risk"
    print(f"\nSample prediction: {label} (bad-risk probability: {probability:.2%})")
    print("\nTo predict on a real applicant, build a feature vector in the same")
    print("order as feature_names above, scale it with the saved scaler, then")
    print("call model.predict() on it.")


if __name__ == "__main__":
    main()
