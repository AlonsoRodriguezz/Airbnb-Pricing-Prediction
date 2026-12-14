import pandas as pd
import pytest

from final_project.feature_engineering import (
    HostTier,
    LocationScore,
    MetroToCenterRatio,
    PersonsPerBedroom,
    RatingIndex,
)


# Two hand-made listings with easy numbers, so expected results can be computed by hand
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


def test_persons_per_bedroom(listings):
    result = PersonsPerBedroom().transform(listings)

    # 4 / (2 + 0.5) = 1.6 ; studio: 2 / (0 + 0.5) = 4.0
    assert result["persons_per_bedroom"].tolist() == pytest.approx([1.6, 4.0])


def test_metro_to_center_ratio(listings):
    result = MetroToCenterRatio().transform(listings)

    # 0.4 / (1.9 + 0.1) = 0.2 ; at the center: 1.0 / (0.0 + 0.1) = 10.0
    assert result["metro_to_center_ratio"].tolist() == pytest.approx([0.2, 10.0])


def test_location_score(listings):
    result = LocationScore().transform(listings)

    # (30 + 50) / 2 = 40 ; (0 + 100) / 2 = 50
    assert result["location_score"].tolist() == pytest.approx([40.0, 50.0])


def test_host_tier(listings):
    result = HostTier().transform(listings)

    # 0 + 2*1 = 2 (business host) ; 1 + 2*0 = 1 (multi-listing host)
    assert result["host_tier"].tolist() == [2, 1]


def test_rating_index(listings):
    result = RatingIndex().transform(listings)

    # 10 * 90 / 100 = 9.0 ; 8 * 50 / 100 = 4.0
    assert result["rating_index"].tolist() == pytest.approx([9.0, 4.0])


# The same checks run once for each of the 5 feature classes
ALL_FEATURES = [PersonsPerBedroom, MetroToCenterRatio, LocationScore, HostTier, RatingIndex]


@pytest.mark.parametrize("feature", ALL_FEATURES)
def test_feature_adds_one_column_and_keeps_rows(feature, listings):
    result = feature().transform(listings)

    assert len(result) == len(listings)
    assert len(result.columns) == len(listings.columns) + 1
    assert set(listings.columns).issubset(result.columns)


@pytest.mark.parametrize("feature", ALL_FEATURES)
def test_feature_does_not_modify_input(feature, listings):
    original = listings.copy()

    feature().transform(listings)

    pd.testing.assert_frame_equal(listings, original)