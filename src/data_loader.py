import pandas as pd
import os

def load_data(file_path):
    """
    Loads the PhiUSIIL Phishing URL Dataset from a CSV file.
    Automatically identifies the target column (label).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    
    print(f"Loading dataset from {file_path}...")
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        print("UTF-8 decoding failed, trying latin1...")
        df = pd.read_csv(file_path, encoding='latin1')
    
    # Identify target column
    possible_targets = ["label", "Label", "class", "Class", "phishing"]
    target_col = None
    for col in possible_targets:
        if col in df.columns:
            target_col = col
            break
            
    if target_col is None:
        raise ValueError("Target column not found in dataset headers.")
    
    print(f"Dataset loaded. Shape: {df.shape}")
    print(f"Target column identified as: {target_col}")
    
    return df, target_col
