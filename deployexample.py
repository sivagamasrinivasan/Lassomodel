from pathlib import Path

from deployexample import FastAPI, HTTPException
import pandas as pd
import numpy as np
import joblib

app = FastAPI(title="Ames Housing Price Prediction API")

BASE_DIR = Path(__file__).resolve().parent
artifact = joblib.load(BASE_DIR / "models" / "best_model.pkl")

model = artifact["model"]
feature_names = artifact["feature_columns"]
target_transform = artifact.get("target_transform", "log1p")


@app.get("/")
def home():
    return {"message": "Ames Housing API is running"}


@app.post("/predict")
def predict(data: dict):
    if not isinstance(data, dict) or not data:
        raise HTTPException(
            status_code=400,
            detail="Request body must be a JSON object of house features",
        )

    missing = [col for col in feature_names if col not in data]
    if missing:
        raise HTTPException(status_code=400, detail={"missing_features": missing})

    # Keep JSON null as None so categorical columns stay object, not float NaN.
    input_df = pd.DataFrame([{col: data[col] for col in feature_names}], columns=feature_names)

    try:
        prediction_log = model.predict(input_df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    if target_transform == "log1p":
        prediction = np.expm1(prediction_log[0])
    else:
        prediction = prediction_log[0]

    if not np.isfinite(prediction):
        raise HTTPException(status_code=400, detail="Invalid prediction")

    return {"predicted_price": float(prediction), "currency": "USD"}
