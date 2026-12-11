# Airfare Price Estimator

🚀 Live Demo: [https://YOUR-STREAMLIT-APP-URL](https://airfare-price-estimation-ebbjvunmzsfxadboe2awdv.streamlit.app/)

A machine learning project that predicts airfare prices.
# Airfare Component Price Estimation Using Machine Learning

Streamlit web app that estimates Indian domestic flight fares (Rs) with regression models.

## Dataset
Kaggle: "Flight Price Prediction" (Ease My Trip). Place `Clean_Dataset.csv` in `dataset/`.
Real data only; nothing is synthetic.

## Setup and run (Windows PowerShell)
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

`python train.py --sample 50000` trains faster on a subset.
If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

## Models
Linear Regression, Decision Tree, Random Forest, Gradient Boosting. The best model by test
RMSE is saved to `models/best_model.joblib` (a full preprocessing + model pipeline).

## Limitations
No calendar dates in the dataset (no seasonality); time-of-day buckets; single source and
period; six cities only; estimates are not live fares.
