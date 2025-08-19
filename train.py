# train.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Reproducibility
rng = np.random.default_rng(42)
n = 2000

# Generate synthetic features
square_feet = rng.integers(500, 5000, size=n)           # 500–5000 sqft
bedrooms    = rng.integers(1, 6, size=n)                # 1–5
bathrooms   = rng.integers(1, 5, size=n)                # 1–4
age         = rng.integers(0, 80, size=n)               # 0–79 years

# Price formula + noise
price = (
    60_000 +
    120 * square_feet +
    25_000 * bedrooms +
    35_000 * bathrooms -
    1_000 * age +
    rng.normal(0, 50_000, size=n)
)

df = pd.DataFrame({
    "square_feet": square_feet,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age": age,
    "price": price
})

FEATURES = ["square_feet", "bedrooms", "bathrooms", "age"]
X = df[FEATURES]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

# ✅ FIX: manual RMSE, no 'squared' parameter
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print(f"MAE : {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R^2 : {r2:,.4f}")

# Save model
to_save = {
    "model": model,
    "features": FEATURES,
    "metadata": {
        "problem_type": "regression",
        "model_type": "RandomForestRegressor"
    }
}
joblib.dump(to_save, "model.pkl")
print("Saved model to model.pkl")
