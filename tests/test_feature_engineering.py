import pandas as pd
import pytest

from airbnb_pricing.feature_engineering import (
    HostTier,
    LocationScore,
    MetroToCenterRatio,
    PersonsPerBedroom,
    RatingIndex,
)


# Two listings; the second one is a studio (bedrooms = 0) at the city center (dist = 0)
@pytest.fixture
def listings():
    return pd.DataFrame({
        "person_capacity": [4, 2],
        "bedrooms": [2, 0],
        "metro_dist": [0.4, 1.0],
        "dist": [1.9, 0.0],
        "attr_index_norm": [30.0, 0.0],
        "rest_index_norm": [50.0, 100.0],
        "multi": [0, 1],
        "biz": [1, 0],
        "cleanliness_rating": [10.0, 8.0],
        "guest_satisfaction_overall": [90.0, 50.0],
    })


# Each test compares the new column with values computed by hand

def test_persons_per_bedroom(listings):
    result = PersonsPerBedroom().fit_transform(listings)

    # 4 / (2 + 0.5) = 1.6  |  2 / (0 + 0.5) = 4.0
    assert result["persons_per_bedroom"].tolist() == pytest.approx([1.6, 4.0])


def test_metro_to_center_ratio(listings):
    result = MetroToCenterRatio().fit_transform(listings)

    # 0.4 / (1.9 + 0.1) = 0.2  |  1.0 / (0.0 + 0.1) = 10.0
    assert result["metro_to_center_ratio"].tolist() == pytest.approx([0.2, 10.0])


def test_location_score(listings):
    result = LocationScore().fit_transform(listings)

    # (30 + 50) / 2 = 40  |  (0 + 100) / 2 = 50
    assert result["location_score"].tolist() == pytest.approx([40.0, 50.0])


def test_host_tier(listings):
    result = HostTier().fit_transform(listings)

    # 0 + 2*1 = 2  |  1 + 2*0 = 1
    assert result["host_tier"].tolist() == [2, 1]


def test_rating_index(listings):
    result = RatingIndex().fit_transform(listings)

    # 10 * 90 / 100 = 9.0  |  8 * 50 / 100 = 4.0
    assert result["rating_index"].tolist() == pytest.approx([9.0, 4.0])