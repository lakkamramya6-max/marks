
import json
import joblib
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Features used for prediction
FEATURES = [
    "study_hours",
    "attendance",
    "previous_marks",
    "sleep_hours"
]

# Load dataset
df = pd.read_csv(BASE_DIR / "data.csv")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES],
    df["final_marks"],
    test_size=0.2,
    random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = {}

# Train and evaluate
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results[name] = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions))
    }

    print(name, results[name])

# Select best model
best = min(results, key=lambda name: results[name]["mae"])

# Save trained model
joblib.dump(models[best], BASE_DIR / "model.pkl")

# Save evaluation metrics
with open(BASE_DIR / "metrics.json", "w") as f:
    json.dump(
        {"model": best, **results[best]},
        f,
        indent=4
    )

print("\nBest model:", best)
print("Model and metrics saved successfully!")
