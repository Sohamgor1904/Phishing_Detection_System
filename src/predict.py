import joblib
import pandas as pd
import numpy as np
from src.feature_engineering import extract_features_from_url
import os

def predict_url(url: str) -> dict:
    """
    Accepts a raw URL, extracts features, and returns prediction results.
    """
    try:
        # Load model and scaler
        if not os.path.exists("models/best_phishing_model.pkl"):
            return {"error": "Model not found. Please train the model first."}
        
        model = joblib.load("models/best_phishing_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        feature_names = joblib.load("models/feature_names.pkl")
        
        # In a real scenario, we might need some dataset-specific features too.
        # However, for new URLs, we only have URL-extracted features.
        # This is a limitation if the model was trained on more than URL features.
        # For simplicity, we will assume the model expects all features from the training set.
        # If the URL is all we have, we might fill other features with 0 or default values.
        
        # 1. Extract URL features
        url_features = extract_features_from_url(url)
        
        # 2. Create a DataFrame with all features (handle missing dataset-specific features)
        # We fill missing features with 0 as a baseline.
        input_data = {f: 0 for f in feature_names}
        input_data.update({k: v for k, v in url_features.items() if k in feature_names})
        
        input_df = pd.DataFrame([input_data])[feature_names]
        
        # 3. Scale features
        input_scaled = scaler.transform(input_df)
        
        # 4. Predict
        prediction_prob = model.predict_proba(input_scaled)[0][1]
        prediction = "Phishing" if prediction_prob > 0.5 else "Legitimate"
        
        return {
            "url": url,
            "prediction": prediction,
            "confidence": float(prediction_prob) if prediction == "Phishing" else float(1 - prediction_prob)
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Test prediction
    test_url = "http://malicious-phishing-site.com"
    print(predict_url(test_url))
