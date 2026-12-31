import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["study_hours", "attendance", "previous_marks", "sleep_hours"]

df = pd.read_csv("data.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df["final_marks"], test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
}
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = {"mae": mean_absolute_error(y_test, pred), "r2": r2_score(y_test, pred)}
    print(name, results[name])

# Keep the model with the smallest average error
best = min(results, key=lambda n: results[n]["mae"])
joblib.dump(models[best], "model.pkl")
with open("metrics.json", "w") as f:
    json.dump({"model": best, **results[best]}, f)
print("Saved:", best)
