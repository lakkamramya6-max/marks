import json
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
model = joblib.load("model.pkl")
with open("metrics.json") as f:
    metrics = json.load(f)

LIMITS = {"study_hours": (0, 10), "attendance": (40, 100),
          "previous_marks": (30, 100), "sleep_hours": (4, 9)}

@app.route("/")
def home():
    return render_template("index.html", metrics=metrics)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    row = {}
    for name, (low, high) in LIMITS.items():
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Enter a number for {name}"), 400
        if not low <= value <= high:
            return jsonify(error=f"{name} must be from {low} to {high}"), 400
        row[name] = value
    mark = float(model.predict(pd.DataFrame([row]))[0])
    return jsonify(prediction=round(min(100, max(0, mark)), 1))

if __name__ == "__main__":
    app.run(debug=True)
