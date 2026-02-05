from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("house_price_model.pkl")

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(
    title="House Price Prediction API",
    description="Public API to predict house prices",
    version="1.0.0"
)


# -----------------------------
# Input Schema (STRICT VALIDATION)
# -----------------------------
class HouseInput(BaseModel):
    Location: str
    Size: float
    Bedrooms: int
    Bathrooms: float
    Condition: str
    Type: str
    property_age: float
    sold_year: int
    sold_month: int
    sold_quarter: int

# -----------------------------
# Health Check
# -----------------------------
@app.get("/")
def health():
    return {"status": "API is running"}

# -----------------------------
# Prediction Endpoint
# -----------------------------
@app.post("/predict")
def predict_price(data: HouseInput):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Predict (log scale)
    log_price = model.predict(df)[0]

    # Convert back to original scale
    price = float(np.expm1(log_price))

    return {
        "predicted_price": round(price, 2)
    }
