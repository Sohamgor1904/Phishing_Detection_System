from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np

class SampledSVC(BaseEstimator, ClassifierMixin):
    def __init__(self, max_samples=10000, **kwargs):
        self.max_samples = max_samples
        self.model = SVC(**kwargs)
        self.classes_ = None
        
    def fit(self, X, y):
        if len(X) > self.max_samples:
            indices = np.random.choice(len(X), self.max_samples, replace=False)
            X_sampled = X[indices] if isinstance(X, np.ndarray) else X.iloc[indices]
            # Use iloc for Series to avoid KeyError with non-sequential labels
            y_sampled = y.iloc[indices] if hasattr(y, 'iloc') else y[indices]
            self.model.fit(X_sampled, y_sampled)
        else:
            self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self
        
    def predict(self, X):
        return self.model.predict(X)
        
    def predict_proba(self, X):
        return self.model.predict_proba(X)

class SampledStackingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators, final_estimator=None, max_samples=20000, **kwargs):
        self.max_samples = max_samples
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.model = StackingClassifier(estimators=estimators, final_estimator=final_estimator, **kwargs)
        self.classes_ = None
        
    def fit(self, X, y):
        if len(X) > self.max_samples:
            indices = np.random.choice(len(X), self.max_samples, replace=False)
            X_sampled = X[indices] if isinstance(X, np.ndarray) else X.iloc[indices]
            y_sampled = y.iloc[indices] if hasattr(y, 'iloc') else y[indices]
            self.model.fit(X_sampled, y_sampled)
        else:
            self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self
        
    def predict(self, X):
        return self.model.predict(X)
        
    def predict_proba(self, X):
        return self.model.predict_proba(X)

def get_models():
    """
    Returns a dictionary of initialized models.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=10),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SampledSVC(max_samples=5000, probability=True, kernel='rbf', max_iter=2000, random_state=42), 
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_jobs=-1, random_state=42)
    }
    
    # Ensemble Models
    rf = models["Random Forest"]
    gb = models["Gradient Boosting"]
    xgb = models["XGBoost"]
    knn = models["KNN"]
    
    models["Voting Classifier"] = VotingClassifier(
        estimators=[('rf', rf), ('gb', gb), ('xgb', xgb)],
        voting='soft'
    )
    
    models["Stacking Classifier"] = SampledStackingClassifier(
        estimators=[('rf', rf), ('gb', gb), ('knn', knn)],
        final_estimator=LogisticRegression(),
        max_samples=20000
    )
    
    return models

def tune_random_forest(X_train, y_train):
    """
    Performs GridSearchCV on Random Forest.
    """
    print("Tuning Random Forest...")
    # Sampling for tuning to speed up process
    if len(X_train) > 20000:
        indices = np.random.choice(len(X_train), 20000, replace=False)
        X_tune = X_train[indices] if isinstance(X_train, np.ndarray) else X_train.iloc[indices]
        y_tune = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
    else:
        X_tune, y_tune = X_train, y_train

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [10, 15],
        "min_samples_split": [2, 5]
    }
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid_search.fit(X_tune, y_tune)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best F1 Score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_
