from src.data_loader import load_data
from src.feature_engineering import apply_feature_engineering
from src.preprocessor import preprocess_data
from src.model import get_models, tune_random_forest
from src.evaluate import evaluate_models, plot_confusion_matrix, plot_feature_importance
from src.predict import predict_url
import joblib
import os
import pandas as pd

def main():
    # 1. Load Data
    data_path = "data/PhiUSIIL_Phishing_URL_Dataset.csv"
    try:
        df, target_col = load_data(data_path)
    except Exception as e:
        import traceback
        print(f"Error loading data: {e}")
        traceback.print_exc()
        return

    # 2. Feature Engineering
    df = apply_feature_engineering(df)
    
    # 3. Preprocessing
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(df, target_col)
    
    # 4. Train Models
    models = get_models()
    trained_models = {}
    
    print("\nTraining models...")
    for name, model in models.items():
        print(f"Fitting {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
    # 5. Evaluate and Compare
    comparison_df = evaluate_models(trained_models, X_test, y_test, feature_names)
    
    # 6. Hyperparameter Tuning
    best_rf = tune_random_forest(X_train, y_train)
    trained_models["Tuned Random Forest"] = best_rf
    
    # Re-evaluate with tuned model
    comparison_df = evaluate_models(trained_models, X_test, y_test, feature_names)
    
    # 7. Model Selection & Persistence
    # Select best model based on F1-Score
    best_model_name = comparison_df.sort_values(by="F1-Score", ascending=False).iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    
    print(f"\nBest model identified: {best_model_name}")
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_phishing_model.pkl")
    print(f"Best model saved to models/best_phishing_model.pkl")
    
    # 8. Generate Final Plots for the Best Model
    plot_confusion_matrix(best_model, X_test, y_test, best_model_name)
    
    # Try to plot feature importance for RF or GB if they are among best or just for reference
    if "Random Forest" in trained_models:
        plot_feature_importance(trained_models["Random Forest"], feature_names, "Random Forest")
    elif "Gradient Boosting" in trained_models:
        plot_feature_importance(trained_models["Gradient Boosting"], feature_names, "Gradient Boosting")

    # 9. Sample Prediction
    print("\nRunning sample prediction...")
    test_url = "https://www.google.com"
    prediction = predict_url(test_url)
    print(f"Result for {test_url}: {prediction}")

if __name__ == "__main__":
    main()
