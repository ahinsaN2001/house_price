# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib

app = FastAPI(
    title="House Price Prediction API",
    description="FastAPI service for predicting house prices (synthetic model).",
    version="1.0.0"
)

# Load model on startup
try:
    saved = joblib.load("model.pkl")
    MODEL = saved["model"]
    FEATURES = saved["features"]
    META = saved.get("metadata", {})
except Exception as e:
    # If model isn't trained yet, raise a clear error
    raise RuntimeError(
        "Failed to load model.pkl. Run `python train.py` first."
    ) from e

# ---- Pydantic Schemas ----
class HouseFeatures(BaseModel):
    square_feet: float = Field(..., gt=0, description="Total area in square feet")
    bedrooms: int = Field(..., ge=0, le=10, description="Number of bedrooms")
    bathrooms: int = Field(..., ge=0, le=10, description="Number of bathrooms")
    age: float = Field(..., ge=0, description="Age of the house in years")

class PredictionOutput(BaseModel):
    prediction: float

# ---- Endpoints ----

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "House Price Prediction API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(payload: HouseFeatures):
    try:
        # Keep feature order consistent with training
        x = np.array([[payload.square_feet, payload.bedrooms, payload.bathrooms, payload.age]])
        pred = float(MODEL.predict(x)[0])
        return PredictionOutput(prediction=pred)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

@app.get("/model-info")
def model_info():
    return {
        "model_type": META.get("model_type", "unknown"),
        "problem_type": META.get("problem_type", "regression"),
        "features": FEATURES
    }
