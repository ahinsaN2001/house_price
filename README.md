# House Price Prediction API (FastAPI)

## Problem
Predict house prices from: square_feet, bedrooms, bathrooms, age.

## Model Choice
RandomForestRegressor — simple, robust baseline for tabular regression.

## How to Run
1. Create/activate a Python env (e.g., Anaconda).
2. `pip install -r requirements.txt`
3. Train: `python train.py`
4. Serve: `uvicorn main:app --reload`
5. Open `http://localhost:8000/docs`

## API
- `GET /` health check
- `POST /predict` — body:
```json
{ "square_feet": 1800, "bedrooms": 3, "bathrooms": 2, "age": 12 }
