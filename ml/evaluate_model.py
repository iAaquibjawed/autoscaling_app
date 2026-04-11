"""
Evaluate all trained models on the held-out test set.
Outputs a comparison report: MAE, RMSE, Precision, Recall, F1
across forecast horizons 5, 10, and 30 minutes.
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              precision_recall_fscore_support,
                              classification_report)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).parent / "models"


def load_test_data():
    test = pd.read_parquet(MODELS_DIR / "test.parquet")
    with open(MODELS_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)
    return test, feature_cols


def evaluate_regressor(model, X, y, model_name):
    if isinstance(model, list):
        cpu_pred = model[0].predict(X)
        mem_pred = model[1].predict(X)
        y_pred = np.column_stack([cpu_pred, mem_pred])
    else:
        y_pred = model.predict(X)

    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    # Per-target metrics
    mae_cpu  = mean_absolute_error(y[:, 0], y_pred[:, 0]) if y_pred.shape[1] > 1 else mae
    mae_mem  = mean_absolute_error(y[:, 1], y_pred[:, 1]) if y_pred.shape[1] > 1 else mae

    return {
        "model":    model_name,
        "mae":      round(mae,      5),
        "rmse":     round(rmse,     5),
        "mae_cpu":  round(mae_cpu,  5),
        "mae_mem":  round(mae_mem,  5),
    }


def evaluate_classifier(clf, le, X, y_true):
    y_enc  = clf.predict(X)
    y_pred = le.inverse_transform(y_enc.astype(int))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred,
                                                  average="weighted",
                                                  zero_division=0)
    report = classification_report(y_true, y_pred, zero_division=0)
    return round(float(p), 4), round(float(r), 4), round(float(f), 4), report


def main():
    print("=== Model Evaluation on Test Set ===\n")

    try:
        test, feature_cols = load_test_data()
    except FileNotFoundError:
        print("Test data not found. Run preprocess.py first.")
        return

    X = test[feature_cols].values.astype("float32")
    y = test[["future_cpu", "future_memory"]].values
    y_cls = test["scaling_decision"].values

    results = []

    # Load classifier
    clf_path = MODELS_DIR / "classifier.joblib"
    le_path  = MODELS_DIR / "label_encoder.joblib"
    clf, le  = None, None
    if clf_path.exists() and le_path.exists():
        clf = joblib.load(clf_path)
        le  = joblib.load(le_path)
        p, r, f, report = evaluate_classifier(clf, le, X, y_cls)
        print(f"Classifier (XGBoost):\n{report}")
    else:
        p = r = f = 0.0

    # Evaluate each saved model
    model_files = {
        "linear_regression": MODELS_DIR / "best_model.joblib",
        "random_forest":     MODELS_DIR / "best_model.joblib",
        "xgboost":           MODELS_DIR / "best_model.joblib",
        "xgboost_fallback":  MODELS_DIR / "best_model.joblib",
    }

    # Read active model name
    name_file = MODELS_DIR / "best_model_name.txt"
    if name_file.exists():
        active = name_file.read_text().strip()
        path   = MODELS_DIR / "best_model.joblib"
        if path.exists():
            model = joblib.load(path)
            metrics = evaluate_regressor(model, X, y, active)
            metrics["precision"] = p
            metrics["recall"]    = r
            metrics["f1"]        = f
            results.append(metrics)

    # LSTM if available
    lstm_path = MODELS_DIR / "lstm_model.keras"
    if lstm_path.exists():
        try:
            import tensorflow as tf
            lstm = tf.keras.models.load_model(str(lstm_path))
            seq_len = 12
            X_seq = np.array([X[i - seq_len:i] for i in range(seq_len, len(X))])
            lstm_pred = lstm.predict(X_seq, verbose=0)
            lstm_mae  = mean_absolute_error(y[seq_len:], lstm_pred)
            lstm_rmse = np.sqrt(mean_squared_error(y[seq_len:], lstm_pred))
            results.append({
                "model":     "lstm",
                "mae":       round(lstm_mae,  5),
                "rmse":      round(lstm_rmse, 5),
                "precision": p, "recall": r, "f1": f
            })
        except Exception as e:
            print(f"LSTM evaluation failed: {e}")

    # Print summary table
    print("\n-- Regression Performance (Test Set) --")
    print(f"{'Model':<25} {'MAE':>10} {'RMSE':>10} {'Precision':>10} {'Recall':>10} {'F1':>8}")
    print("-" * 75)
    for r_item in results:
        print(f"{r_item['model']:<25} "
              f"{r_item['mae']:>10.5f} "
              f"{r_item['rmse']:>10.5f} "
              f"{r_item.get('precision',0):>10.4f} "
              f"{r_item.get('recall',0):>10.4f} "
              f"{r_item.get('f1',0):>8.4f}")

    # Save evaluation results
    eval_path = MODELS_DIR / "evaluation_results.json"
    with open(eval_path, "w") as f_out:
        json.dump(results, f_out, indent=2)
    print(f"\nResults saved to {eval_path}")


if __name__ == "__main__":
    main()
