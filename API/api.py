
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="Predicts Airbnb listing prices across 10 European cities.",
    version="1.0.0"
)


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


@app.post("/predict")
def predict(listing: AirbnbListing):
    return {
        "message": "Listing received successfully",
        "city": listing.city,
        "bedrooms": listing.bedrooms
    }
