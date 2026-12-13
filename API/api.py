from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_PATH = "artifacts/pipeline.joblib"

# Holds the loaded model; stays empty if the file does not exist
model = {}


# Runs on server startup (before yield) and shutdown (after yield)
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model["pipeline"] = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        pass

    yield

    model.clear()


# Sri (lifespan added)
app = FastAPI(
    title="Airbnb Price Prediction API",
    description="Predicts Airbnb listing prices across 10 European cities.",
    version="1.0.0",
    lifespan=lifespan
)


# Sri: input schema; FastAPI returns 422 if a field breaks the rules
class AirbnbListing(BaseModel):
    city: Literal[
        "amsterdam", "athens", "barcelona", "berlin",
        "budapest", "lisbon", "london", "paris",
        "rome", "vienna"
    ]

    room_type: Literal[
        "Entire home/apt", "Private room", "Shared room"
    ]

    person_capacity: int = Field(ge=1, le=6)
    host_is_superhost: bool
    multi: Literal[0, 1]
    biz: Literal[0, 1]

    cleanliness_rating: float = Field(ge=0, le=10)
    guest_satisfaction_overall: float = Field(ge=0, le=100)

    bedrooms: int = Field(ge=0, le=10)
    dist: float = Field(ge=0)
    metro_dist: float = Field(ge=0)

    attr_index_norm: float = Field(ge=0, le=100)
    rest_index_norm: float = Field(ge=0, le=100)

    is_weekend: Literal[0, 1]


# Sri: endpoint definition
@app.post("/predict")
def predict(listing: AirbnbListing):
    if "pipeline" not in model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Single row with the same format as the training CSV
    df = pd.DataFrame([listing.model_dump()])

    # The pipeline handles features, one-hot encoding, prediction and back-transform to EUR
    prediction = model["pipeline"].predict(df)

    return {"predicted_price": round(float(prediction[0]), 2)}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in model}