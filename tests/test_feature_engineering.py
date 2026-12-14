# tests/test_feature_engineering.py

import pandas as pd
import pytest

from final_project.feature_engineering import (
    HostTier,
    LocationScore,
    MetroToCenterRatio,
    PersonsPerBedroom,
    RatingIndex,
)


# Fake data: 2 listings with simple numbers, so we can compute the right answers by hand.
# Listing 2 is an edge case: a studio (bedrooms = 0) located at the city center (dist = 0).
# Any test that has a parameter called "listings" receives this DataFrame automatically.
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


# Each of the next 5 tests does the same 3 steps:
#   1. apply one feature to the fake data
#   2. take the new column as a list
#   3. check it equals the values computed by hand
# pytest.approx tolerates tiny decimal errors (e.g. 1.6000000000000001 instead of 1.6).

def test_persons_per_bedroom(listings):
    result = PersonsPerBedroom().transform(listings)

    # 4 / (2 + 0.5) = 1.6  |  2 / (0 + 0.5) = 4.0  (no division by zero for the studio)
    assert result["persons_per_bedroom"].tolist() == pytest.approx([1.6, 4.0])


def test_metro_to_center_ratio(listings):
    result = MetroToCenterRatio().transform(listings)

    # 0.4 / (1.9 + 0.1) = 0.2  |  1.0 / (0.0 + 0.1) = 10.0  (no division by zero at the center)
    assert result["metro_to_center_ratio"].tolist() == pytest.approx([0.2, 10.0])


def test_location_score(listings):
    result = LocationScore().transform(listings)

    # (30 + 50) / 2 = 40  |  (0 + 100) / 2 = 50
    assert result["location_score"].tolist() == pytest.approx([40.0, 50.0])


def test_host_tier(listings):
    result = HostTier().transform(listings)

    # 0 + 2*1 = 2  |  1 + 2*0 = 1
    assert result["host_tier"].tolist() == [2, 1]


def test_rating_index(listings):
    result = RatingIndex().transform(listings)

    # 10 * 90 / 100 = 9.0  |  8 * 50 / 100 = 4.0
    assert result["rating_index"].tolist() == pytest.approx([9.0, 4.0])


# The next 2 tests are general rules that every feature must follow.
# parametrize runs each test once per class in ALL_FEATURES (5 times each = 10 tests),
# so we write the check once instead of copying it 5 times.
ALL_FEATURES = [PersonsPerBedroom, MetroToCenterRatio, LocationScore, HostTier, RatingIndex]


@pytest.mark.parametrize("feature", ALL_FEATURES)
def test_feature_adds_one_column_and_keeps_rows(feature, listings):
    result = feature().transform(listings)

    # Same number of rows: 2 listings in, 2 listings out
    assert len(result) == len(listings)

    # Exactly one new column: 10 columns in, 11 out
    assert len(result.columns) == len(listings.columns) + 1

    # No original column was deleted
    assert set(listings.columns).issubset(result.columns)


@pytest.mark.parametrize("feature", ALL_FEATURES)
def test_feature_does_not_modify_input(feature, listings):
    # Save a copy of the data before applying the feature
    original = listings.copy()

    feature().transform(listings)

    # The input data must be exactly the same as before (cell by cell)
    pd.testing.assert_frame_equal(listings, original)