import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
import os

def preprocess_data(df, target_col):
    """
    Cleans and prepares data for modeling.
    """
    print("Beginning preprocessing...")
    
    # Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"Removed {initial_rows - len(df)} duplicate rows.")
    
    # Separate features and target
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    # Drop hard-to-encode string columns that feature engineering already covered or are unique
    # We keep only numeric columns for now to simplify
    # Unless there are specific categorical ones we want to keep
    string_cols = X.select_dtypes(include=['object']).columns.tolist()
    print(f"Dropping raw string columns: {string_cols}")
    X = X.drop(columns=string_cols)
    
    # Handle missing values
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler for later inference
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved to models/scaler.pkl")
    
    # Save feature names for inference
    joblib.dump(X.columns.tolist(), "models/feature_names.pkl")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()
