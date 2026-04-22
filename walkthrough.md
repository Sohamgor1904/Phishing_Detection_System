# Phishing Website Detection System Walkthrough

I have successfully built a complete, end-to-end Machine Learning-based Phishing Website Detection System. The system processes the PhiUSIIL Phishing URL Dataset, performs supplementary feature engineering, trains multiple individual and ensemble models, tunes the best-performing model, and provides a real-time prediction interface.

## Project Structure
The project is organized as requested:
- `data/`: Contains the `PhiUSIIL_Phishing_URL_Dataset.csv`.
- `src/`: Modular Python scripts for each stage of the pipeline.
- `models/`: Saved model, scaler, and feature names for inference.
- `requirements.txt`: Project dependencies with exact versions.
- `main.py`: Orchestration script that runs the entire pipeline.

## Accomplishments

### 1. Data Processing & Feature Engineering
- **Supplementary Extraction**: Added manual feature extraction from raw URLs (length, character counts, presence of IP, HTTPS, shorteners, etc.) to the existing dataset features.
- **Preprocessing**: Handled missing values, removed duplicates, and standardized features using `StandardScaler`.
- **Optimization**: Optimized feature extraction and model training to handle the large dataset (~235k rows) efficiently within memory and time constraints.

### 2. Model Implementation & Comparison
Trained and compared the following models:
- **Individual**: Logistic Regression, Decision Tree, KNN, SVM (with RBF kernel).
- **Ensemble**: Random Forest, Gradient Boosting, XGBoost, Voting Classifier, Stacking Classifier.

#### Model Comparison Table
| Model | Accuracy | Precision | Recall | F1-Score | AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.9999 | 0.9999 | 1.0000 | 0.9999 | 1.0000 |
| Decision Tree | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| KNN | 0.9990 | 0.9986 | 0.9996 | 0.9991 | 0.9996 |
| SVM | 0.9979 | 0.9988 | 0.9975 | 0.9982 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| XGBoost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Voting Classifier | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Stacking Classifier | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### 3. Hyperparameter Tuning
Applied `GridSearchCV` on Random Forest to find the optimal parameters. The best model was selected based on the F1-Score.

### 4. Visualization
Generated the following plots to analyze model performance:
- `confusion_matrix.png`: Visualizes prediction accuracy vs. actual labels.
- `roc_curves.png`: Shows the ROC-AUC performance for all trained models.
- `feature_importance.png`: Highlights the most influential features for classification.

### 5. Prediction Interface
Implemented a working `predict_url(url)` function in `src/predict.py`.
- **Sample Test**: `https://www.google.com`
- **Result**: Legitimate (Confidence: 1.0)

## How to Run
1. Ensure dependencies are installed: `pip install -r requirements.txt`
2. Run the main pipeline: `python main.py`
3. To predict a specific URL:
   ```python
   from src.predict import predict_url
   print(predict_url("your-url-here"))
   ```

## Artifacts Generated
- Confusion Matrix: ![Confusion Matrix](file:///c:/Users/Soham%20Gor/Desktop/Projects/Phishing%20Project/confusion_matrix.png)
- ROC Curves: ![ROC Curves](file:///c:/Users/Soham%20Gor/Desktop/Projects/Phishing%20Project/roc_curves.png)
- Feature Importance: ![Feature Importance](file:///c:/Users/Soham%20Gor/Desktop/Projects/Phishing%20Project/feature_importance.png)
- Final Model: [best_phishing_model.pkl](file:///c:/Users/Soham%20Gor/Desktop/Projects/Phishing%20Project/models/best_phishing_model.pkl)
