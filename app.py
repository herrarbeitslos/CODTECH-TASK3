"""
app.py
-------
Flask web app + REST API for the Customer Churn Prediction model.

Endpoints:
    GET  /                -> web UI (form to enter customer details)
    POST /predict          -> form submission, renders result on the page
    POST /api/predict       -> JSON API, returns prediction as JSON
    GET  /api/schema        -> returns the feature schema (for building forms / API clients)
    GET  /api/health        -> health check

Author: Kartikay Verma
"""

import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_model.pkl")
SCHEMA_PATH = os.path.join(BASE_DIR, "model", "feature_schema.json")

app = Flask(__name__)

# Load model and schema once at startup
model = joblib.load(MODEL_PATH)
with open(SCHEMA_PATH) as f:
    schema = json.load(f)

NUMERIC_FEATURES = schema["numeric_features"]
CATEGORICAL_FEATURES = schema["categorical_features"]
ALL_FEATURES = NUMERIC_FEATURES + list(CATEGORICAL_FEATURES.keys())


def build_input_dataframe(payload: dict) -> pd.DataFrame:
    """Validate and convert an incoming payload (dict) into a 1-row DataFrame
    in the exact format the trained pipeline expects."""
    row = {}
    missing = []

    for feat in NUMERIC_FEATURES:
        if feat not in payload or payload[feat] in ("", None):
            missing.append(feat)
        else:
            try:
                row[feat] = float(payload[feat])
            except (TypeError, ValueError):
                raise ValueError(f"Feature '{feat}' must be numeric.")

    for feat in CATEGORICAL_FEATURES:
        if feat not in payload or payload[feat] in ("", None):
            missing.append(feat)
        else:
            row[feat] = payload[feat]

    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    return pd.DataFrame([row], columns=ALL_FEATURES)


def predict_single(payload: dict) -> dict:
    df = build_input_dataframe(payload)
    proba = model.predict_proba(df)[0, 1]
    pred = int(proba >= 0.5)
    return {
        "churn_prediction": "Yes" if pred == 1 else "No",
        "churn_probability": round(float(proba), 4),
        "risk_level": (
            "High" if proba >= 0.66 else "Medium" if proba >= 0.33 else "Low"
        ),
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        result=None,
    )


@app.route("/predict", methods=["POST"])
def predict_form():
    """Handles the HTML form submission from the web UI."""
    payload = request.form.to_dict()
    error = None
    result = None
    try:
        result = predict_single(payload)
    except ValueError as e:
        error = str(e)

    return render_template(
        "index.html",
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        result=result,
        error=error,
        form_values=payload,
    )


@app.route("/api/predict", methods=["POST"])
def predict_api():
    """JSON REST API endpoint.

    Example:
        POST /api/predict
        {
          "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
          "Dependents": "No", "tenure": 5, "PhoneService": "Yes",
          "MultipleLines": "No", "InternetService": "Fiber optic",
          "OnlineSecurity": "No", "TechSupport": "No", "StreamingTV": "Yes",
          "Contract": "Month-to-month", "PaperlessBilling": "Yes",
          "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5,
          "TotalCharges": 427.5
        }
    """
    if not request.is_json:
        return jsonify({"error": "Request body must be JSON"}), 400

    payload = request.get_json()
    try:
        result = predict_single(payload)
        return jsonify({"success": True, "prediction": result})
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Internal error: {e}"}), 500


@app.route("/api/schema", methods=["GET"])
def get_schema():
    return jsonify(schema)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
