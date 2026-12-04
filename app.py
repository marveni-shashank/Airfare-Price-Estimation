"""AIRFARE PRICE ESTIMATOR - Streamlit web app. Run train.py first."""
import datetime as dt
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(page_title="Airfare Price Estimator", page_icon="✈️", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(135deg,#0b3d91,#1e88e5); padding: 2rem 2.2rem;
       border-radius: 16px; color: #fff; margin-bottom: 1.2rem;}
.hero h1 {color:#fff; margin:0; font-size: 2.2rem; letter-spacing: 1px;}
.hero p {margin:.3rem 0 0 0; opacity:.92;}
.card {background:#f4f8ff; border:1px solid #cfe0ff; border-radius:14px;
       padding:1.1rem 1.3rem; margin-bottom:.8rem; color:#0b2a5b;}
.card h4 {margin-top:0; color:#0b3d91;}
.result {background: linear-gradient(135deg,#e3f0ff,#ffffff); border:2px solid #1e88e5;
         border-radius:18px; padding:1.5rem; text-align:center; margin-top:1rem; color:#0b2a5b;}
.result .price {font-size:3rem; font-weight:800; color:#0b3d91;}
@media (max-width: 640px) {.hero h1{font-size:1.5rem;} .result .price{font-size:2.1rem;}}
</style>
""", unsafe_allow_html=True)

STOP_OPTIONS = {"Non-stop": 0, "1 stop": 1, "2+ stops": 2}


@st.cache_resource
def load_artifacts():
    model_path, meta_path = MODEL_DIR / "best_model.joblib", MODEL_DIR / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        return None, None
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))


def time_bucket(hour: int) -> str:
    """Map clock hour to the dataset's time-of-day buckets (assumed boundaries)."""
    if 4 <= hour < 8:
        return "Early_Morning"
    if 8 <= hour < 12:
        return "Morning"
    if 12 <= hour < 16:
        return "Afternoon"
    if 16 <= hour < 20:
        return "Evening"
    if 20 <= hour < 24:
        return "Night"
    return "Late_Night"


def header():
    st.markdown("""<div class="hero"><h1>✈️ AIRFARE PRICE ESTIMATOR</h1>
    <p>Machine-learning based flight fare estimation for Indian domestic routes</p></div>""",
                unsafe_allow_html=True)


def page_home():
    st.markdown("""<div class="card"><h4>Project Introduction</h4>
    Flight prices change with the route, airline, booking window and travel class. This
    project trains regression models on historical Indian flight-price data to estimate a fare
    before you book.</div>
    <div class="card"><h4>Project Objective</h4>
    Build and compare machine-learning regression models (Linear Regression, Decision Tree,
    Random Forest, Gradient Boosting) and deploy the best one in a simple web application that
    returns an estimated fare in Indian Rupees (₹).</div>""", unsafe_allow_html=True)
    st.subheader("How the prediction system works")
    c1, c2, c3, c4 = st.columns(4)
    steps = [("1. Data", "Historical flight prices are cleaned: duplicates and invalid rows removed."),
             ("2. Features", "Categories are one-hot encoded; numbers are imputed and scaled."),
             ("3. Training", "Four models are trained on 80% of the data and tested on 20%."),
             ("4. Prediction", "The best model (lowest RMSE) estimates your fare.")]
    for col, (t, d) in zip([c1, c2, c3, c4], steps):
        col.markdown(f'<div class="card"><h4>{t}</h4>{d}</div>', unsafe_allow_html=True)
    st.info("Go to **Fare Prediction** in the sidebar to try it.")


def page_predict(model, meta):
    st.subheader("Fare Prediction")
    today = dt.date.today()
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        source = c1.selectbox("Source city", meta["cities"], index=0)
        dest = c2.selectbox("Destination city", meta["cities"],
                            index=1 if len(meta["cities"]) > 1 else 0)
        airline = c3.selectbox("Airline", meta["airlines"])
        c4, c5, c6 = st.columns(3)
        travel_class = c4.selectbox("Travel class", meta["classes"])
        travel_date = c5.date_input("Travel date", value=today + dt.timedelta(days=15),
                                    min_value=today, max_value=today + dt.timedelta(days=365))
        dep_time = c6.time_input("Departure time", value=dt.time(9, 0))
        c7, c8, c9 = st.columns(3)
        duration = c7.number_input("Flight duration (hours)", min_value=0.5, max_value=50.0,
                                   value=2.5, step=0.25)
        stops_label = c8.selectbox("Number of stops", list(STOP_OPTIONS))
        mode = c9.radio("Days before booking", ["Calculate from travel date", "Enter manually"])
        manual_days = st.number_input("Manual days before departure (used if 'Enter manually')",
                                      min_value=0, max_value=365, value=15)
        submitted = st.form_submit_button("Predict Fare", type="primary")

    if not submitted:
        return
    if source == dest:
        st.error("Source and destination cities must be different.")
        return

    days_left = (travel_date - today).days if mode.startswith("Calculate") else int(manual_days)
    used_days = min(max(days_left, meta["days_left_min"]), meta["days_left_max"])
    if used_days != days_left:
        st.warning(f"The training data covers {meta['days_left_min']}-{meta['days_left_max']} days "
                   f"before departure, so {used_days} days was used for this estimate.")
    if not meta["duration_min"] <= duration <= meta["duration_max"]:
        st.warning(f"Duration is outside the training range "
                   f"({meta['duration_min']:.2f}-{meta['duration_max']:.2f} h); "
                   "the estimate may be unreliable.")

    arrival_dt = dt.datetime.combine(travel_date, dep_time) + dt.timedelta(hours=float(duration))
    row = pd.DataFrame([{
        "airline": airline, "source_city": source, "destination_city": dest,
        "travel_class": travel_class,
        "departure_time": time_bucket(dep_time.hour),
        "arrival_time": time_bucket(arrival_dt.hour),
        "num_stops": STOP_OPTIONS[stops_label],
        "duration": float(duration), "days_left": used_days}])
    try:
        fare = max(float(model.predict(row)[0]), 0.0)
    except Exception as exc:  # show a friendly message instead of a traceback
        st.error(f"Prediction failed: {exc}")
        return

    mae = meta["best_scores"]["MAE"]
    st.markdown(f"""<div class="result"><div>Estimated Fare</div>
    <div class="price">₹ {fare:,.0f}</div>
    <div>{source} → {dest} | {airline} | {travel_class}</div>
    <div style="margin-top:.5rem;font-size:.95rem;">Departs {dep_time.strftime('%H:%M')}
    ({row.loc[0, 'departure_time']}), arrives about {arrival_dt.strftime('%H:%M')}
    ({row.loc[0, 'arrival_time']}) | {stops_label} | {used_days} days before departure</div>
    <div style="margin-top:.5rem;font-size:.85rem;">On the test set, the model's average error was
    about ₹{mae:,.0f}. Treat this as an estimate, not a booking price.</div></div>""",
                unsafe_allow_html=True)


def page_performance(meta):
    st.subheader("Model Performance")
    needed = ["metrics.csv", "actual_vs_predicted.csv", "feature_importance.csv"]
    if any(not (MODEL_DIR / f).exists() for f in needed):
        st.error("Report files not found in models/. Run `python train.py` first.")
        return
    metrics = pd.read_csv(MODEL_DIR / "metrics.csv")
    st.markdown(f"**Selected model:** {meta['best_model']} (lowest test RMSE). "
                f"Trained on {meta['n_train']:,} rows, tested on {meta['n_test']:,} rows.")
    st.dataframe(metrics.style.format({"MAE": "₹{:,.0f}", "RMSE": "₹{:,.0f}", "R2": "{:.4f}"}),
                 use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    avp = pd.read_csv(MODEL_DIR / "actual_vs_predicted.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(avp["actual"], avp["predicted"], s=8, alpha=0.4, color="#1e88e5")
    lim = [0, max(avp["actual"].max(), avp["predicted"].max())]
    ax.plot(lim, lim, "r--", label="Perfect prediction")
    ax.set_xlabel("Actual fare (₹)")
    ax.set_ylabel("Predicted fare (₹)")
    ax.set_title(f"Actual vs Predicted - {meta['best_model']}")
    ax.legend()
    col1.pyplot(fig)

    fi = pd.read_csv(MODEL_DIR / "feature_importance.csv")
    grouped = fi.groupby("group")["importance"].sum().sort_values(ascending=False).reset_index()
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    sns.barplot(data=grouped, x="importance", y="group", color="#1e88e5", ax=ax2)
    ax2.set_title("Feature importance (by flight feature)")
    ax2.set_xlabel("Importance")
    ax2.set_ylabel("")
    col2.pyplot(fig2)

    with st.expander("Top 15 individual encoded features"):
        top = fi.head(15)
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        sns.barplot(data=top, x="importance", y="feature", color="#0b3d91", ax=ax3)
        st.pyplot(fig3)

    top3 = ", ".join(grouped["group"].head(3))
    st.markdown(f"**Interpretation:** for this model, the most influential flight features are "
                f"**{top3}**. Importance shows how much each feature helped the model reduce "
                "prediction error. It describes association in the data, not cause and effect.")


def page_about():
    st.subheader("About Project")
    st.markdown("""<div class="card"><h4>Technologies Used</h4>
    Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit.</div>
    <div class="card"><h4>Machine Learning Methodology</h4>
    1) Load and clean data (invalid prices, duplicates). 2) Select features (airline, cities,
    class, departure/arrival time-of-day, stops, duration, days left). 3) One-hot encode
    categories, impute and scale numbers inside a Scikit-learn Pipeline, fitted on training data
    only to avoid leakage. 4) 80/20 train-test split with a fixed random seed (42).
    5) Train Linear Regression, Decision Tree, Random Forest and Gradient Boosting.
    6) Compare MAE, RMSE and R² on the test set and save the best model.</div>
    <div class="card"><h4>Limitations</h4>
    • The dataset has no calendar dates, so seasonality, festivals and weekday effects are not
    modelled; the travel date only sets the booking window.<br>
    • Times are grouped into six time-of-day buckets, not exact minutes.<br>
    • Data comes from one booking website over a limited period; real prices change over time
    and across sites.<br>
    • Only routes among the dataset's six cities are supported.<br>
    • Predictions are estimates, not live or guaranteed fares.</div>""",
                unsafe_allow_html=True)


def main():
    header()
    model, meta = load_artifacts()
    page = st.sidebar.radio("Navigation", ["Home", "Fare Prediction",
                                           "Model Performance", "About Project"])
    if page == "Home":
        page_home()
    elif page == "About Project":
        page_about()
    elif model is None:
        st.error("Trained model not found. Run `python train.py` first, then reload this page.")
    elif page == "Fare Prediction":
        page_predict(model, meta)
    else:
        page_performance(meta)


if __name__ == "__main__":
    main()
