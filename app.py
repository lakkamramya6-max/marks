
import os
import json
import joblib
import pandas as pd
from pathlib import Path
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained ML model
model_path = BASE_DIR / "model.pkl"
model = joblib.load(model_path)

# Load model evaluation metrics
metrics_path = BASE_DIR / "metrics.json"
with open(metrics_path, "r") as f:
    metrics = json.load(f)

# Input validation limits
LIMITS = {
    "study_hours": (0, 10),
    "attendance": (40, 100),
    "previous_marks": (30, 100),
    "sleep_hours": (4, 9)
}


@app.route("/")
def home():
    return render_template("index.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify(error="Invalid input data"), 400

    row = {}

    for name, (low, high) in LIMITS.items():

        try:
            value = float(data[name])

        except (KeyError, TypeError, ValueError):
            return jsonify(
                error=f"Enter a valid number for {name}"
            ), 400

        if not low <= value <= high:
            return jsonify(
                error=f"{name} must be between {low} and {high}"
            ), 400

        row[name] = value

    # Predict student marks
    prediction = model.predict(pd.DataFrame([row]))[0]

    mark = round(min(100, max(0, float(prediction))), 1)

    return jsonify(prediction=mark)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
