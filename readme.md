# Predictive Model – Full Machine Learning Lifecycle (Python)

This project demonstrates a **complete, end‑to‑end predictive modeling workflow** in Python using `scikit-learn`. It is designed as a **learning reference** and a **starting template** for real-world machine learning projects.

The example uses a built-in dataset and walks through every major stage of the ML lifecycle—from data loading to model persistence and inference.

---

## Project Overview

**Goal:**
Build and evaluate a binary classification model, then save and reuse it for future predictions.

**Key Concepts Covered:**
- Data loading and inspection
- Exploratory Data Analysis (EDA)
- Train/test splitting
- Feature scaling
- Model pipelines
- Model evaluation
- Hyperparameter tuning
- Model persistence (save/load)
- Inference on new data

---

## Model Used

- **Algorithm:** Logistic Regression
- **Framework:** scikit-learn
- **Evaluation Metrics:**
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC AUC

---

## Project Structure

```text
Machine Learning Examples/
│
├── main.py                     # Full ML lifecycle implementation
├── churn_prediction_model.pkl  # Saved model (generated after running)
├── README.md                   # Project documentation
└── .venv/                      # Virtual environment (recommended)
```

---

## Requirements

- Python **3.9+** recommended
- pip

### Python Packages

```text
numpy
pandas
scikit-learn
joblib
```

---

## Setup Instructions (Recommended)

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install numpy pandas scikit-learn joblib
```

### 4. Select the interpreter in VS Code

- Press **Ctrl + Shift + P**
- Choose **Python: Select Interpreter**
- Select `.venv`

---

## Running the Program

From the project directory:

```bash
python main.py
```

The script will:
1. Load the dataset
2. Train a baseline model
3. Evaluate performance
4. Tune hyperparameters
5. Save the best model
6. Load the saved model
7. Run a prediction on new data

---

## Model Persistence

The trained model is saved using `joblib`:

```python
joblib.dump(best_model, "churn_prediction_model.pkl")
```

You can later load it with:

```python
loaded_model = joblib.load("churn_prediction_model.pkl")
```

This allows you to reuse the model without retraining.

---

## Example Inference

```python
prediction = loaded_model.predict(new_sample)
prediction_proba = loaded_model.predict_proba(new_sample)
```

This simulates how the model would behave in production when receiving new data.

---

## Production Next Steps

To take things further:

- Replace the dataset with your own CSV or database source
- Wrap the model in a REST API (FastAPI or Flask)
- Add experiment tracking (MLflow)
- Monitor model performance and data drift
- Automate retraining pipelines (Airflow, Prefect)
- Deploy to cloud services (AWS, Azure, GCP)

---

## Troubleshooting

**Common Issues:**
- Import errors → Interpreter mismatch
- Pylance warnings → Packages not installed in active environment

**Fix:**
Always install packages using:

```bash
python -m pip install <package>
```

---

## License

This project is provided for educational purposes. You are free to use, modify, and extend it.

---

## Acknowledgments

- scikit-learn documentation
- Python open-source community