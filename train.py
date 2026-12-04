"""Train and compare regression models for airfare estimation.

Usage:
    python train.py                 # full dataset
    python train.py --sample 50000  # faster run on a random subset
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Clean_Dataset.csv"
MODEL_DIR = BASE_DIR / "models"

CAT_COLS = ["airline", "source_city", "destination_city", "travel_class",
            "departure_time", "arrival_time"]
NUM_COLS = ["num_stops", "duration", "days_left"]
TARGET = "price"
REQUIRED = ["airline", "source_city", "departure_time", "stops", "arrival_time",
            "destination_city", "class", "duration", "days_left", "price"]
STOPS_MAP = {"zero": 0, "non-stop": 0, "0": 0, "one": 1, "1": 1,
             "two_or_more": 2, "2": 2, "two": 2, "3": 2}


def load_and_clean(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"[ERROR] Dataset not found at: {path}\n"
                 "Download 'Clean_Dataset.csv' from Kaggle (Flight Price Prediction) "
                 "and place it in the dataset/ folder.")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    print(f"Loaded {len(df):,} rows. Columns: {list(df.columns)}")

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Dataset is missing expected columns: {missing}. "
                 "Use Kaggle's 'Clean_Dataset.csv' (Flight Price Prediction).")

    df = df.rename(columns={"class": "travel_class"})
    df = df.drop(columns=[c for c in df.columns if c.startswith("unnamed")], errors="ignore")

    for c in CAT_COLS:
        df[c] = df[c].astype("string").str.strip()
    df["num_stops"] = df["stops"].astype("string").str.strip().str.lower().map(STOPS_MAP)
    for c in ["duration", "days_left", TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[CAT_COLS + NUM_COLS + [TARGET]]
    before = len(df)
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]
    print(f"Dropped {before - len(df):,} rows with missing/invalid price.")

    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df):,} duplicate rows.")
    print("Remaining missing values per column (handled by imputers in the pipeline):")
    print(df.isna().sum().to_string())
    return df.reset_index(drop=True)


def build_pipeline(model) -> Pipeline:
    num = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])
    return Pipeline([("preprocess", pre), ("model", model)])


def evaluate(y_true, y_pred) -> dict:
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred))}


def feature_importance(pipe: Pipeline) -> pd.DataFrame:
    names = [n.split("__", 1)[1] for n in pipe.named_steps["preprocess"].get_feature_names_out()]
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:  # linear model: absolute coefficient size (features are standardised)
        values = np.abs(model.coef_)
        values = values / values.sum()

    def group(n):
        for c in CAT_COLS:
            if n.startswith(c + "_"):
                return c
        return n

    out = pd.DataFrame({"feature": names, "importance": values})
    out["group"] = out["feature"].map(group)
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--sample", type=int, default=None,
                        help="Optional random subset size for faster training")
    args = parser.parse_args()

    df = load_and_clean(args.data)
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=SEED).reset_index(drop=True)
        print(f"Using random sample of {len(df):,} rows.")

    X, y = df[CAT_COLS + NUM_COLS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED)
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=20, min_samples_leaf=5,
                                               random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=80, max_depth=18,
                                               min_samples_leaf=5, n_jobs=-1,
                                               random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=5,
                                                       learning_rate=0.1,
                                                       random_state=SEED),
    }

    results, fitted = [], {}
    for name, model in models.items():
        print(f"\nTraining {name} ...")
        start = time.time()
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)          # preprocessing fitted on training data only
        scores = evaluate(y_test, pipe.predict(X_test))
        scores.update({"Model": name, "Train time (s)": round(time.time() - start, 1)})
        results.append(scores)
        fitted[name] = pipe
        print(f"  MAE={scores['MAE']:.2f}  RMSE={scores['RMSE']:.2f}  R2={scores['R2']:.4f}")

    metrics = pd.DataFrame(results)[["Model", "MAE", "RMSE", "R2", "Train time (s)"]]
    metrics = metrics.sort_values("RMSE").reset_index(drop=True)
    best_name = metrics.loc[0, "Model"]       # lowest test RMSE
    best_pipe = fitted[best_name]
    print("\n=== Model comparison (test set) ===")
    print(metrics.to_string(index=False))
    print(f"\nBest model (lowest RMSE): {best_name}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODEL_DIR / "best_model.joblib", compress=3)
    metrics.to_csv(MODEL_DIR / "metrics.csv", index=False)
    feature_importance(best_pipe).to_csv(MODEL_DIR / "feature_importance.csv", index=False)

    preds = best_pipe.predict(X_test)
    avp = pd.DataFrame({"actual": y_test.values, "predicted": preds})
    avp.sample(min(2000, len(avp)), random_state=SEED).to_csv(
        MODEL_DIR / "actual_vs_predicted.csv", index=False)

    metadata = {
        "best_model": best_name,
        "n_rows_used": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "seed": SEED,
        "airlines": sorted(df["airline"].dropna().unique().tolist()),
        "cities": sorted(set(df["source_city"].dropna()) | set(df["destination_city"].dropna())),
        "classes": sorted(df["travel_class"].dropna().unique().tolist()),
        "duration_min": float(df["duration"].min()),
        "duration_max": float(df["duration"].max()),
        "days_left_min": int(df["days_left"].min()),
        "days_left_max": int(df["days_left"].max()),
        "best_scores": metrics.loc[0, ["MAE", "RMSE", "R2"]].to_dict(),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved model and reports to: {MODEL_DIR}")


if __name__ == "__main__":
    main()
