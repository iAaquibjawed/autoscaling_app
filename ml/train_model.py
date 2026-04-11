"""
Train ML models on Google Cluster Workload Traces 2011.

Models trained:
  1. Linear Regression   (baseline)
  2. Random Forest
  3. XGBoost
  4. LSTM (TensorFlow/Keras)

For each model:
  - Trains CPU & memory regressors
  - Secondary classifier: scale_out / scale_in / maintain
  - Evaluates on validation set (MAE, RMSE, precision, recall, F1)
  - Best model (lowest CPU MAE) is serialised to models/best_model.joblib
  - All metrics saved to models/metrics.json
"""

import os
import sys
import json
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              classification_report, precision_recall_fscore_support)
import xgboost as xgb

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

PERFORMANCE_THRESHOLD_MAE = 0.10   # If best MAE > this, trigger fallback warning

# -----------------------------------------------------------------------------
def load_data():
    """Load preprocessed parquet files."""
    train = pd.read_parquet(MODELS_DIR / "train.parquet")
    val   = pd.read_parquet(MODELS_DIR / "val.parquet")
    test  = pd.read_parquet(MODELS_DIR / "test.parquet")

    with open(MODELS_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)

    return train, val, test, feature_cols


def get_xy(df, feature_cols):
    X = df[feature_cols].values.astype("float32")
    y_reg   = df[["future_cpu", "future_memory"]].values.astype("float32")
    y_class = df["scaling_decision"].values
    return X, y_reg, y_class


def eval_regression(model, X, y_true, name=""):
    y_pred = model.predict(X)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"  [{name}] MAE={mae:.5f}  RMSE={rmse:.5f}")
    return mae, rmse, y_pred


def eval_classifier(model, X, y_true, le, name=""):
    y_pred_enc = model.predict(X)
    y_pred     = le.inverse_transform(y_pred_enc.astype(int))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted",
                                                  zero_division=0)
    print(f"  [{name}] Precision={p:.3f}  Recall={r:.3f}  F1={f:.3f}")
    return p, r, f


# -----------------------------------------------------------------------------
def train_linear_regression(X_train, y_train):
    print("\nTraining Linear Regression...")
    model = MultiOutputRegressor(LinearRegression())
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    print("\nTraining Random Forest...")
    model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=100, max_depth=15,
                              n_jobs=-1, random_state=42)
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, X_val, y_val):
    print("\nTraining XGBoost...")
    models = []
    for i, target in enumerate(["cpu", "memory"]):
        print(f"  Fitting XGBoost for {target}...")
        m = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=20,
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        m.fit(X_train, y_train[:, i],
              eval_set=[(X_val, y_val[:, i])],
              verbose=False)
        models.append(m)
    return models


def train_lstm(X_train, y_train, X_val, y_val, seq_len=12):
    """Train LSTM with sequence windows."""
    print("\nTraining LSTM...")
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        tf.get_logger().setLevel("ERROR")
    except ImportError:
        print("  TensorFlow not installed. Skipping LSTM.")
        return None

    def make_sequences(X, y, seq_len):
        Xs, ys = [], []
        for i in range(seq_len, len(X)):
            Xs.append(X[i - seq_len:i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    X_tr_seq, y_tr_seq = make_sequences(X_train, y_train, seq_len)
    X_vl_seq, y_vl_seq = make_sequences(X_val, y_val, seq_len)

    n_features = X_train.shape[1]
    model = Sequential([
        LSTM(64, input_shape=(seq_len, n_features), return_sequences=True),
        Dropout(0.3),
        LSTM(32, return_sequences=False),
        Dropout(0.3),
        Dense(16, activation="relu"),
        Dense(2)   # cpu + memory
    ])
    model.compile(optimizer="adam", loss="mae")

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, min_lr=1e-5)
    ]

    history = model.fit(
        X_tr_seq, y_tr_seq,
        validation_data=(X_vl_seq, y_vl_seq),
        epochs=50, batch_size=64,
        callbacks=callbacks, verbose=1
    )

    model.save(MODELS_DIR / "lstm_model.keras")
    return model, seq_len


# -----------------------------------------------------------------------------
def train_classifier(X_train, y_class_train, le):
    """Train XGBoost classifier for scaling decisions."""
    y_enc = le.fit_transform(y_class_train)
    clf = xgb.XGBClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=5,
        random_state=42, n_jobs=-1, verbosity=0,
        eval_metric="mlogloss"
    )
    clf.fit(X_train, y_enc)
    return clf


# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", type=int, default=0)
    args = parser.parse_args()

    print("=== AutoScale ML - Model Training ===")
    print(f"Job ID: {args.job_id}")

    # -- Load data --
    try:
        train, val, test, feature_cols = load_data()
    except FileNotFoundError:
        print("Preprocessed data not found. Running preprocessing first...")
        import preprocess
        train, val, test, feature_cols = preprocess.main()

    X_train, y_train, y_class_train = get_xy(train, feature_cols)
    X_val,   y_val,   y_class_val   = get_xy(val,   feature_cols)
    X_test,  y_test,  y_class_test  = get_xy(test,  feature_cols)

    print(f"Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

    le = LabelEncoder()

    # -- Train all models --
    results = {}

    # 1. Linear Regression
    lr_model = train_linear_regression(X_train, y_train)
    lr_mae, lr_rmse, _ = eval_regression(lr_model, X_val, y_val, "LinearRegression")
    results["linear_regression"] = {"model": lr_model, "mae": lr_mae, "rmse": lr_rmse}

    # 2. Random Forest
    rf_model = train_random_forest(X_train, y_train)
    rf_mae, rf_rmse, _ = eval_regression(rf_model, X_val, y_val, "RandomForest")
    results["random_forest"] = {"model": rf_model, "mae": rf_mae, "rmse": rf_rmse}

    # 3. XGBoost
    xgb_models = train_xgboost(X_train, y_train, X_val, y_val)
    xgb_pred = np.column_stack([m.predict(X_val) for m in xgb_models])
    xgb_mae  = mean_absolute_error(y_val, xgb_pred)
    xgb_rmse = np.sqrt(mean_squared_error(y_val, xgb_pred))
    print(f"  [XGBoost] MAE={xgb_mae:.5f}  RMSE={xgb_rmse:.5f}")
    results["xgboost"] = {"model": xgb_models, "mae": xgb_mae, "rmse": xgb_rmse}

    # 4. LSTM (may be skipped if TF not available)
    lstm_result = train_lstm(X_train, y_train, X_val, y_val)
    if lstm_result is not None:
        lstm_model, seq_len = lstm_result
        X_vl_seq = np.array([X_val[i-seq_len:i] for i in range(seq_len, len(X_val))])
        lstm_pred = lstm_model.predict(X_vl_seq, verbose=0)
        lstm_mae  = mean_absolute_error(y_val[seq_len:], lstm_pred)
        lstm_rmse = np.sqrt(mean_squared_error(y_val[seq_len:], lstm_pred))
        print(f"  [LSTM] MAE={lstm_mae:.5f}  RMSE={lstm_rmse:.5f}")
        results["lstm"] = {"model": lstm_model, "mae": lstm_mae, "rmse": lstm_rmse, "seq_len": seq_len}

    # -- Classifier --
    clf = train_classifier(X_train, y_class_train, le)
    clf_p, clf_r, clf_f = eval_classifier(clf, X_val, y_class_val, le, "Classifier")
    joblib.dump(clf, MODELS_DIR / "classifier.joblib")
    joblib.dump(le,  MODELS_DIR / "label_encoder.joblib")

    # -- Pick best model by MAE --
    best_name = min(results, key=lambda k: results[k]["mae"])
    best      = results[best_name]
    print(f"\nBest model: {best_name.upper()} (MAE={best['mae']:.5f})")

    # -- Save best model --
    if best_name == "xgboost":
        joblib.dump(xgb_models, MODELS_DIR / "best_model.joblib")
    elif best_name == "lstm":
        pass  # already saved as .keras
    else:
        joblib.dump(best["model"], MODELS_DIR / "best_model.joblib")

    with open(MODELS_DIR / "best_model_name.txt", "w") as f:
        f.write(best_name)

    # -- Save all metrics --
    metrics = {}
    for name, r in results.items():
        # Evaluate classifier per model name for this entry
        metrics[name] = {
            "mae":             r["mae"],
            "rmse":            r["rmse"],
            "precision":       float(clf_p),
            "recall":          float(clf_r),
            "f1":              float(clf_f),
            "training_samples": int(len(X_train)),
            "deployed":        (name == best_name)
        }

    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nMetrics saved to {MODELS_DIR / 'metrics.json'}")

    # -- Performance check --
    if best["mae"] > PERFORMANCE_THRESHOLD_MAE:
        print(f"\nWARNING: Best MAE ({best['mae']:.5f}) exceeds threshold ({PERFORMANCE_THRESHOLD_MAE}).")
        print("Consider running: python3 fallback_model.py")
    else:
        print(f"\nModel performance is within acceptable range (MAE < {PERFORMANCE_THRESHOLD_MAE}).")

    print("\n=== Training complete ===")
    return metrics


if __name__ == "__main__":
    main()
