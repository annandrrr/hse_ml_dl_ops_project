import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
    model_path = model_dir / "model.pkl"

    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)

    yield


app = FastAPI(title="Airbnb Price Prediction API", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request) -> dict[str, float]:
    features = pd.DataFrame([listing.model_dump()])
    prediction = request.app.state.pipeline.predict(features)
    return {"predicted_price": float(prediction[0])}