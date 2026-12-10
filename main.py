from deployexample import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib

app = FastAPI(title="Ames House Prediction API")

model = joblib.load("models/ames_selected_model.pkl")


class HouseInput(BaseModel):
    OverallQual: int = Field(ge=1, le=10)
    GrLivArea: float = Field(gt=0)
    GarageCars: int = Field(ge=0)
    TotalBsmtSF: float = Field(ge=0)
    YearBuilt: int
    FullBath: int = Field(ge=0)
    BedroomAbvGr: int = Field(ge=0)
    TotRmsAbvGrd: int = Field(ge=0)
    Neighborhood: str
    KitchenQual: str
    GarageArea: float = Field(ge=0)
    LotArea: float = Field(gt=0)


@app.post("/predict")
def predict_price(house: HouseInput):

    data = pd.DataFrame([house.model_dump()])

    prediction_log = model.predict(data)[0]

    prediction = np.expm1(prediction_log)

    return {"predicted_price": round(float(prediction), 2)}
