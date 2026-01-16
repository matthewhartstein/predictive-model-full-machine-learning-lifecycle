# Predictive Model with a Full Machine Learning Lifecycle
# -------------------------------------------------
# This example demonstrates an end-to-end ML workflow in Python:
# 1. Problem definition
# 2. Data loading
# 3. Exploratory Data Analysis (EDA)
# 4. Data preprocessing
# 5. Model training
# 6. Model evaluation
# 7. Model tuning
# 8. Model persistence (saving/loading)
# 9. Inference (prediction on new data)

# =================================================
# 1. Problem Definition
# =================================================
# Goal: Predict whether a customer will churn (binary classification)
# Dataset: Example using sklearn's built-in breast cancer dataset

# =================================================
# 2. Import Libraries
# =================================================
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import joblib

# =================================================
# 3. Load Data
# =================================================
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print("Dataset shape:", X.shape)
print("Target distribution:\n", y.value_counts())

# =================================================
# 4. Exploratory Data Analysis (EDA)
# =================================================
print("\nBasic statistics:\n", X.describe().T.head())
print("\nMissing values per column:\n", X.isnull().sum().head())

# =================================================
# 5. Train/Test Split
# =================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =================================================
# 6. Preprocessing & Model Pipeline
# =================================================
# StandardScaler + Logistic Regression
pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# =================================================
# 7. Model Training
# =================================================
pipeline.fit(X_train, y_train)

# =================================================
# 8. Model Evaluation
# =================================================
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1": f1_score(y_test, y_pred),
    "ROC_AUC": roc_auc_score(y_test, y_proba)
}

print("\nEvaluation Metrics:")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

# =================================================
# 9. Hyperparameter Tuning
# =================================================
param_grid = {
    "model__C": [0.01, 0.1, 1, 10],
    "model__penalty": ["l2"],
    "model__solver": ["lbfgs"]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:", grid_search.best_params_)
print("Best CV ROC AUC:", grid_search.best_score_)

best_model = grid_search.best_estimator_

# =================================================
# 10. Re-evaluate Tuned Model
# =================================================
y_pred_best = best_model.predict(X_test)
y_proba_best = best_model.predict_proba(X_test)[:, 1]

print("\nTuned Model ROC AUC:", roc_auc_score(y_test, y_proba_best))

# =================================================
# 11. Save Model (Model Persistence)
# =================================================
joblib.dump(best_model, "churn_prediction_model.pkl")
print("\nModel saved as churn_prediction_model.pkl")

# =================================================
# 12. Load Model & Inference
# =================================================
loaded_model = joblib.load("churn_prediction_model.pkl")

# Simulate new incoming data (single sample)
new_sample = X_test.iloc[[0]]

prediction = loaded_model.predict(new_sample)[0]
prediction_proba = loaded_model.predict_proba(new_sample)[0, 1]

print("\nNew Sample Prediction:", prediction)
print("Prediction Probability:", prediction_proba)

# =================================================
# 13. Next Steps (Production)
# =================================================
# - Add input validation
# - Monitor data drift & model performance
# - Wrap model in an API (FastAPI / Flask)
# - Automate retraining with pipelines (Airflow, Prefect)
# - Log experiments (MLflow)