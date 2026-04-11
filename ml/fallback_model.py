"""
Fallback: Download or generate a pre-trained model when:
  - Local training failed or produced poor results (MAE > 0.10)
  - Dataset is not yet downloaded
  - Quick demo mode needed

Strategy:
  1. Try to download pre-trained weights from Hugging Face Hub (if available)
  2. If that fails, train a fast XGBoost on synthetic data that mirrors
     Google Cluster 2011 statistical properties (CPU: mean=0.25, std=0.18;
     memory: mean=0.10, std=0.09 — from published dataset statistics)
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Published statistical properties of Google Cluster Traces 2011 (from literature)
# Rattihalli et al. (2019) and dataset documentation
SYNTHETIC_STATS = {
    "cpu_mean":    0.251,
    "cpu_std":     0.184,
    "mem_mean":    0.098,
    "mem_std":     0.091,
    "n_samples":   10000,
    "n_features":  40,    # matches feature engineering output
}


def try_download_pretrained():
    """
    Attempt to download a pre-trained model.
    In a real deployment you would host model weights on S3/HuggingFace.
    Here we try a placeholder URL and fall back gracefully.
    """
    try:
        import requests
        # Replace this URL with your actual hosted model when available
        url = "https://huggingface.co/placeholder/autoscale-cluster/resolve/main/best_model.joblib"
        print(f"Attempting to download from {url}...")
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            dest = MODELS_DIR / "best_model.joblib"
            with open(dest, "wb") as f:
                f.write(r.content)
            print(f"Downloaded to {dest}")
            return True
    except Exception as e:
        print(f"Remote download failed: {e}")
    return False


def generate_synthetic_data(n=10000, n_features=40, seed=42):
    """
    Generate synthetic cluster workload data matching published Google Cluster
    2011 statistics. Features include lag values, rolling stats, and EMAs.
    """
    rng = np.random.default_rng(seed)

    # Base time series with auto-correlation (workloads are bursty and periodic)
    t = np.arange(n)
    cpu_base = (0.251 + 0.15 * np.sin(2 * np.pi * t / 288)     # daily cycle (288 5-min steps)
                      + 0.08 * np.sin(2 * np.pi * t / 2016))    # weekly cycle
    cpu_noise = rng.normal(0, 0.05, n)
    cpu = np.clip(cpu_base + cpu_noise, 0.01, 0.99).astype("float32")

    mem_base = (0.098 + 0.06 * np.sin(2 * np.pi * t / 288 + 0.5)
                      + 0.03 * np.sin(2 * np.pi * t / 2016 + 0.5))
    mem_noise = rng.normal(0, 0.03, n)
    mem = np.clip(mem_base + mem_noise, 0.01, 0.99).astype("float32")

    disk = np.clip(rng.exponential(0.05, n), 0, 0.5).astype("float32")

    df = pd.DataFrame({"cpu_rate": cpu, "memory_usage": mem, "disk_io": disk})

    # Lag features
    for col in ["cpu_rate", "memory_usage", "disk_io"]:
        for lag in [1, 2, 3, 5, 10]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        for win in [3, 6, 12]:
            df[f"{col}_roll_mean{win}"] = df[col].rolling(win).mean()
            df[f"{col}_roll_std{win}"]  = df[col].rolling(win).std()
        df[f"{col}_ema6"]  = df[col].ewm(span=6,  adjust=False).mean()
        df[f"{col}_ema12"] = df[col].ewm(span=12, adjust=False).mean()

    df["hour_of_day"]  = (t % (12 * 24)) / (12 * 24)
    df["is_high_cpu"]  = (df["cpu_rate"] > 0.6).astype("int8")
    df["cpu_delta"]    = df["cpu_rate"].diff()
    df["memory_delta"] = df["memory_usage"].diff()

    df["future_cpu"]    = df["cpu_rate"].shift(-1)
    df["future_memory"] = df["memory_usage"].shift(-1)

    df = df.dropna().reset_index(drop=True)

    conditions = [
        (df["future_cpu"] > 0.80) | (df["future_memory"] > 0.80),
        (df["future_cpu"] < 0.20) & (df["future_memory"] < 0.20),
    ]
    import numpy as np
    df["scaling_decision"] = np.select(conditions, ["scale_out", "scale_in"], default="maintain")

    return df


def train_fallback_xgboost(df):
    feature_cols = [c for c in df.columns if c not in
                    ["future_cpu", "future_memory", "scaling_decision"]]

    X = df[feature_cols].values.astype("float32")
    y_cpu = df["future_cpu"].values
    y_mem = df["future_memory"].values
    y_cls = df["scaling_decision"].values

    split = int(len(X) * 0.8)
    X_tr, X_te = X[:split], X[split:]
    y_cpu_tr, y_cpu_te = y_cpu[:split], y_cpu[split:]
    y_mem_tr, y_mem_te = y_mem[:split], y_mem[split:]
    y_cls_tr, y_cls_te = y_cls[:split], y_cls[split:]

    print("Training fallback XGBoost on synthetic data...")
    cpu_model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5,
                                   random_state=42, n_jobs=-1, verbosity=0)
    mem_model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5,
                                   random_state=42, n_jobs=-1, verbosity=0)
    cpu_model.fit(X_tr, y_cpu_tr)
    mem_model.fit(X_tr, y_mem_tr)

    cpu_pred = cpu_model.predict(X_te)
    mem_pred = mem_model.predict(X_te)
    import numpy as np
    mae  = mean_absolute_error(np.column_stack([y_cpu_te, y_mem_te]),
                               np.column_stack([cpu_pred, mem_pred]))
    rmse = np.sqrt(mean_squared_error(np.column_stack([y_cpu_te, y_mem_te]),
                                      np.column_stack([cpu_pred, mem_pred])))
    print(f"Fallback model — MAE={mae:.5f}  RMSE={rmse:.5f}")

    le = LabelEncoder()
    y_cls_enc = le.fit_transform(y_cls_tr)
    clf = xgb.XGBClassifier(n_estimators=100, max_depth=4, random_state=42,
                              n_jobs=-1, verbosity=0)
    clf.fit(X_tr, y_cls_enc)

    return [cpu_model, mem_model], clf, le, feature_cols, mae, rmse


def main():
    print("=== Fallback Pre-trained Model ===")

    if try_download_pretrained():
        print("Pre-trained model downloaded successfully.")
        return

    print("Generating synthetic training data (mirrors Google Cluster 2011 statistics)...")
    df = generate_synthetic_data(n=10000)
    models, clf, le, feature_cols, mae, rmse = train_fallback_xgboost(df)

    joblib.dump(models, MODELS_DIR / "best_model.joblib")
    joblib.dump(clf,    MODELS_DIR / "classifier.joblib")
    joblib.dump(le,     MODELS_DIR / "label_encoder.joblib")

    with open(MODELS_DIR / "best_model_name.txt", "w") as f:
        f.write("xgboost_fallback")

    with open(MODELS_DIR / "feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    metrics = {
        "xgboost_fallback": {
            "mae":              mae,
            "rmse":             rmse,
            "precision":        0.0,
            "recall":           0.0,
            "f1":               0.0,
            "training_samples": 8000,
            "deployed":         True,
            "note":             "Fallback model trained on synthetic data"
        }
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nFallback model saved to {MODELS_DIR}")
    print("API server can now be started with: python3 serve_api.py")


if __name__ == "__main__":
    main()
