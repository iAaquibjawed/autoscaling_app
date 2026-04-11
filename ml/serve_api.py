"""
Flask REST API - serves ML model predictions to the Rails dashboard.

Endpoints:
  GET  /health            - liveness probe
  GET  /model_status      - active model info + metrics
  POST /predict           - predict CPU/memory + scaling decision
  POST /shap              - SHAP feature importance for one sample
  GET  /metrics           - all model evaluation metrics
"""

import json
import os
import warnings
import numpy as np
import joblib
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

MODELS_DIR = Path(__file__).parent / "models"

# --- Load artefacts at startup ------------------------------------------------
def load_artefacts():
    artefacts = {}

    model_name_file = MODELS_DIR / "best_model_name.txt"
    if not model_name_file.exists():
        print("No trained model found. Run train_model.py or fallback_model.py first.")
        return artefacts

    artefacts["model_name"] = model_name_file.read_text().strip()

    # Regression model
    best_model_path = MODELS_DIR / "best_model.joblib"
    if best_model_path.exists():
        artefacts["reg_model"] = joblib.load(best_model_path)
    else:
        # Try LSTM
        lstm_path = MODELS_DIR / "lstm_model.keras"
        if lstm_path.exists():
            try:
                import tensorflow as tf
                artefacts["reg_model"] = tf.keras.models.load_model(str(lstm_path))
                artefacts["model_name"] = "lstm"
            except Exception as e:
                print(f"Could not load LSTM: {e}")

    # Classifier
    clf_path = MODELS_DIR / "classifier.joblib"
    if clf_path.exists():
        artefacts["classifier"] = joblib.load(clf_path)

    le_path = MODELS_DIR / "label_encoder.joblib"
    if le_path.exists():
        artefacts["label_encoder"] = joblib.load(le_path)

    # Feature columns
    fc_path = MODELS_DIR / "feature_cols.json"
    if fc_path.exists():
        with open(fc_path) as f:
            artefacts["feature_cols"] = json.load(f)

    # Metrics
    metrics_path = MODELS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            artefacts["metrics"] = json.load(f)

    # SHAP explainer (lazy-loaded on first request)
    artefacts["shap_explainer"] = None

    print(f"Loaded model: {artefacts.get('model_name', 'none')}")
    return artefacts


ARTEFACTS = load_artefacts()


# --- Feature construction -----------------------------------------------------
def build_feature_vector(data: dict, feature_cols: list) -> np.ndarray:
    """
    Build a feature vector from raw input features.
    In production the rolling/lag features come from a live time-series buffer.
    For the API demo we construct synthetic lag/rolling values from the inputs.
    """
    cpu  = float(data.get("cpu_rate",     0.5))
    mem  = float(data.get("memory_usage", 0.5))
    disk = float(data.get("disk_io",      0.1))
    pri  = int(data.get("task_priority",  1))
    sch  = int(data.get("scheduling_class", 0))

    # Build a dict matching all feature column names
    feat = {}
    for col in feature_cols:
        if col == "cpu_rate":
            feat[col] = cpu
        elif col == "memory_usage":
            feat[col] = mem
        elif col == "disk_io":
            feat[col] = disk
        elif col == "hour_of_day":
            import datetime
            now = datetime.datetime.utcnow()
            feat[col] = (now.hour * 60 + now.minute) / 1440.0
        elif col == "is_high_cpu":
            feat[col] = 1 if cpu > 0.6 else 0
        elif col == "cpu_delta":
            feat[col] = 0.0
        elif col == "memory_delta":
            feat[col] = 0.0
        elif "cpu_rate" in col and "lag" in col:
            noise = np.random.normal(0, 0.02)
            feat[col] = np.clip(cpu + noise, 0, 1)
        elif "memory_usage" in col and "lag" in col:
            noise = np.random.normal(0, 0.01)
            feat[col] = np.clip(mem + noise, 0, 1)
        elif "disk_io" in col and "lag" in col:
            feat[col] = disk
        elif "cpu_rate" in col and "roll" in col:
            feat[col] = cpu
        elif "memory_usage" in col and "roll" in col:
            feat[col] = mem
        elif "disk_io" in col and "roll" in col:
            feat[col] = disk
        elif "cpu_rate" in col and "ema" in col:
            feat[col] = cpu
        elif "memory_usage" in col and "ema" in col:
            feat[col] = mem
        elif "disk_io" in col and "ema" in col:
            feat[col] = disk
        else:
            feat[col] = 0.0

    return np.array([feat[c] for c in feature_cols], dtype="float32")


def predict_with_model(model, model_name, X):
    """Run prediction handling both XGBoost list and sklearn/keras models."""
    if isinstance(model, list):
        # XGBoost dual-model [cpu_model, mem_model]
        cpu_pred = float(model[0].predict(X.reshape(1, -1))[0])
        mem_pred = float(model[1].predict(X.reshape(1, -1))[0])
    elif "lstm" in model_name.lower():
        seq_len = 12
        X_seq = np.tile(X, (seq_len, 1)).reshape(1, seq_len, -1)
        pred = model.predict(X_seq, verbose=0)[0]
        cpu_pred, mem_pred = float(pred[0]), float(pred[1])
    else:
        pred = model.predict(X.reshape(1, -1))[0]
        if hasattr(pred, "__len__"):
            cpu_pred, mem_pred = float(pred[0]), float(pred[1])
        else:
            cpu_pred = float(pred)
            mem_pred = cpu_pred * 0.4

    return np.clip(cpu_pred, 0, 1), np.clip(mem_pred, 0, 1)


def get_shap_explainer(model, X_background):
    """Lazily initialise SHAP explainer."""
    if ARTEFACTS.get("shap_explainer") is not None:
        return ARTEFACTS["shap_explainer"]
    try:
        import shap
        model_name = ARTEFACTS.get("model_name", "")
        if isinstance(model, list):
            explainer = shap.TreeExplainer(model[0])
        elif "lstm" in model_name:
            explainer = shap.DeepExplainer(model, X_background[:50])
        else:
            explainer = shap.TreeExplainer(model)
        ARTEFACTS["shap_explainer"] = explainer
        return explainer
    except Exception as e:
        print(f"SHAP explainer init failed: {e}")
        return None


# --- Routes -------------------------------------------------------------------
@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": "reg_model" in ARTEFACTS})


@app.route("/model_status")
def model_status():
    metrics = ARTEFACTS.get("metrics", {})
    model_name = ARTEFACTS.get("model_name", "none")
    model_metrics = metrics.get(model_name, {})
    return jsonify({
        "status":        "loaded" if "reg_model" in ARTEFACTS else "no_model",
        "active_model":  model_name,
        "mae":           model_metrics.get("mae"),
        "rmse":          model_metrics.get("rmse"),
        "models_available": list(metrics.keys()),
        "performance_ok":  model_metrics.get("mae", 1.0) < 0.10
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "reg_model" not in ARTEFACTS:
        return jsonify({"error": "No model loaded. Run train_model.py or fallback_model.py"}), 503

    data         = request.get_json(force=True) or {}
    features     = data.get("features", data)
    horizon      = int(data.get("horizon", 5))
    feature_cols = ARTEFACTS.get("feature_cols", [])

    if not feature_cols:
        return jsonify({"error": "feature_cols not found"}), 500

    X = build_feature_vector(features, feature_cols)
    model      = ARTEFACTS["reg_model"]
    model_name = ARTEFACTS["model_name"]

    cpu_pred, mem_pred = predict_with_model(model, model_name, X)

    # Scale decision classification
    scaling_decision = "maintain"
    confidence       = 0.80
    if "classifier" in ARTEFACTS and "label_encoder" in ARTEFACTS:
        clf = ARTEFACTS["classifier"]
        le  = ARTEFACTS["label_encoder"]
        clf_input = X.reshape(1, -1)
        pred_enc  = clf.predict(clf_input)[0]
        scaling_decision = le.inverse_transform([int(pred_enc)])[0]
        proba = clf.predict_proba(clf_input)[0]
        confidence = float(np.max(proba))
    else:
        if cpu_pred > 0.80 or mem_pred > 0.80:
            scaling_decision = "scale_out"
            confidence = float(min(max(cpu_pred, mem_pred), 0.99))
        elif cpu_pred < 0.20 and mem_pred < 0.20:
            scaling_decision = "scale_in"
            confidence = float(1.0 - max(cpu_pred, mem_pred))

    # Metrics for this model
    metrics     = ARTEFACTS.get("metrics", {})
    model_m     = metrics.get(model_name, {})
    mae         = model_m.get("mae",  0.0)
    rmse        = model_m.get("rmse", 0.0)

    # Simplified SHAP values (feature importance proxy when full SHAP is slow)
    shap_values = {}
    if isinstance(model, list):
        imp = getattr(model[0], "feature_importances_", None)
        if imp is not None:
            top_idx = np.argsort(imp)[::-1][:8]
            shap_values = {feature_cols[i]: float(imp[i]) for i in top_idx}

    return jsonify({
        "model":             model_name,
        "cpu_predicted":     round(cpu_pred, 6),
        "memory_predicted":  round(mem_pred, 6),
        "scaling_decision":  scaling_decision,
        "confidence":        round(confidence, 4),
        "forecast_horizon":  horizon,
        "mae":               round(mae,  6),
        "rmse":              round(rmse, 6),
        "shap_values":       shap_values
    })


@app.route("/shap", methods=["POST"])
def shap_endpoint():
    if "reg_model" not in ARTEFACTS:
        return jsonify({"error": "No model loaded"}), 503

    data         = request.get_json(force=True) or {}
    features     = data.get("features", data)
    feature_cols = ARTEFACTS.get("feature_cols", [])

    X     = build_feature_vector(features, feature_cols)
    model = ARTEFACTS["reg_model"]

    try:
        import shap
        if isinstance(model, list):
            explainer  = shap.TreeExplainer(model[0])
            shap_vals  = explainer.shap_values(X.reshape(1, -1))[0]
        else:
            explainer  = shap.TreeExplainer(model)
            shap_vals  = explainer.shap_values(X.reshape(1, -1))[0]
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]

        top_idx    = np.argsort(np.abs(shap_vals))[::-1][:10]
        shap_dict  = {feature_cols[i]: float(shap_vals[i]) for i in top_idx}
        return jsonify({"shap_values": shap_dict, "base_value": float(explainer.expected_value
                        if not isinstance(explainer.expected_value, list)
                        else explainer.expected_value[0])})
    except Exception as e:
        # Fallback to feature importance
        if isinstance(model, list) and hasattr(model[0], "feature_importances_"):
            imp     = model[0].feature_importances_
            top_idx = np.argsort(imp)[::-1][:10]
            shap_dict = {feature_cols[i]: float(imp[i]) for i in top_idx}
            return jsonify({"shap_values": shap_dict, "base_value": 0.0,
                            "note": "feature importance used (SHAP unavailable)"})
        return jsonify({"error": str(e)}), 500


@app.route("/metrics")
def metrics_endpoint():
    return jsonify(ARTEFACTS.get("metrics", {}))


# --- Main ---------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("ML_API_PORT", 5001))
    print(f"Starting AutoScale ML API on port {port}...")
    print("Endpoints: /health  /model_status  /predict  /shap  /metrics")
    app.run(host="0.0.0.0", port=port, debug=False)
