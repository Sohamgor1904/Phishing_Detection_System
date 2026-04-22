# Phishing Website Detection System

An end-to-end Machine Learning pipeline designed to detect phishing websites using the PhiUSIIL Phishing URL Dataset. The system processes raw data, applies feature engineering, trains and compares multiple individual and ensemble models, performs hyperparameter tuning, and provides a real-time prediction interface for identifying malicious URLs.

## Project Overview

Phishing attacks remain a significant cybersecurity threat. This project tackles the problem by analyzing URL characteristics to distinguish legitimate websites from fraudulent ones. By utilizing a comprehensive dataset and deploying various machine learning models, this system achieves extremely high accuracy in classifying URLs.

## Key Features

- **Robust Data Processing**: Handles large datasets (~235k rows), managing missing values and removing duplicates.
- **Advanced Feature Engineering**: Extracts meaningful supplementary features directly from raw URLs, including:
  - URL length and character counts (dots, hyphens, etc.)
  - Presence of IP addresses in the domain
  - Protocol verification (HTTP/HTTPS)
  - Detection of common URL shorteners
- **Extensive Model Training & Evaluation**: Evaluates multiple machine learning models:
  - **Individual Models**: Logistic Regression, Decision Tree, K-Nearest Neighbors (KNN), Support Vector Machines (SVM).
  - **Ensemble Models**: Random Forest, Gradient Boosting, XGBoost, Voting Classifier, Stacking Classifier.
- **Hyperparameter Optimization**: Uses `GridSearchCV` to fine-tune the best-performing model (Random Forest) for optimal F1-Score.
- **Real-time Prediction Interface**: Includes a practical inference module to test new, unseen URLs instantly.

## Project Structure

```text
├── data/
│   └── PhiUSIIL_Phishing_URL_Dataset.csv   # Raw dataset (Ensure this is downloaded/placed here)
├── models/                                 # Directory for saving the trained model and scalers
│   └── best_phishing_model.pkl             # Persisted best-performing model (Generated after running)
├── src/                                    # Source code modules
│   ├── data_loader.py                      # Data loading utilities
│   ├── feature_engineering.py              # URL feature extraction logic
│   ├── preprocessor.py                     # Data scaling and formatting
│   ├── model.py                            # Model definition and tuning scripts
│   ├── evaluate.py                         # Evaluation metrics and visualization
│   └── predict.py                          # Inference script for real-time predictions
├── notebooks/                              # Jupyter notebooks for EDA (if applicable)
├── requirements.txt                        # Python dependencies
└── main.py                                 # Orchestrator script to run the full pipeline
```

## Setup & Installation

### Prerequisites

- Python 3.8+
- Recommended: Create a virtual environment

### Installation Steps

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd "Phishing Project"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure Data is Available:**
   Make sure the `PhiUSIIL_Phishing_URL_Dataset.csv` dataset is located inside the `data/` directory.

## How to Run

### Training the Pipeline
To run the complete data processing, training, and evaluation pipeline, execute the main script:

```bash
python main.py
```
*Note: This will train the models, output performance metrics to the console, save the best model to the `models/` folder, and generate visualization plots (confusion matrix, ROC curves, feature importance) in the root directory.*

### Running a Prediction
You can use the prediction module to classify a specific URL directly from another script or interactive Python session:

```python
from src.predict import predict_url

url_to_test = "https://www.google.com"
result = predict_url(url_to_test)

print(f"Prediction for {url_to_test}: {result}")
```

## Results Summary

The models were rigorously evaluated based on Accuracy, Precision, Recall, F1-Score, and AUC. 

The ensemble models, particularly **Random Forest**, **Gradient Boosting**, and **XGBoost**, achieved near-perfect accuracy (up to 1.0) on the test set. 

Visual artifacts generated during training include:
- `confusion_matrix.png`: To visualize true vs. predicted classifications.
- `roc_curves.png`: Demonstrating the ROC-AUC performance.
- `feature_importance.png`: Highlighting the most critical URL attributes used by the model for classification.
