import numpy as np
import pandas as pd
import pytest

from final_project.preprocess import Transformer


CAT_COLS = ["city", "room_type"]
NUM_COLS = ["bedrooms", "dist"]


@pytest.fixture
def listings():
    return pd.DataFrame({
        "city": ["paris", "barcelona", "paris"],
        "room_type": ["Private room", "Entire home/apt", "Entire home/apt"],
        "bedrooms": [1, 2, 3],
        "dist": [0.5, 1.5, 2.5],
        "lat": [48.8, 41.4, 48.9],  # not listed in CAT_COLS or NUM_COLS: must be dropped
    })


@pytest.fixture
def fitted_transformer(listings):
    return Transformer(cat_cols=CAT_COLS, num_cols=NUM_COLS).fit(listings)


def test_output_shape(fitted_transformer, listings):
    result = fitted_transformer.transform(listings)

    # 2 cities + 2 room types (one-hot) + 2 numeric columns = 6; "lat" is dropped
    assert result.shape == (3, 6)


def test_one_hot_encoding(fitted_transformer, listings):
    result = fitted_transformer.transform(listings)

    # Categories are sorted: [barcelona, paris] and [Entire home/apt, Private room]
    # First row is paris + Private room
    assert result[0, :4].tolist() == [0, 1, 0, 1]


def test_numeric_columns_pass_through_unchanged(fitted_transformer, listings):
    result = fitted_transformer.transform(listings)

    np.testing.assert_array_equal(result[:, 4], listings["bedrooms"])
    np.testing.assert_array_equal(result[:, 5], listings["dist"])


def test_unknown_category_is_encoded_as_zeros(fitted_transformer):
    new_listing = pd.DataFrame({
        "city": ["madrid"],
        "room_type": ["Shared room"],
        "bedrooms": [1],
        "dist": [1.0],
        "lat": [40.4],
    })

    result = fitted_transformer.transform(new_listing)

    # Unseen city and room type do not raise an error; their one-hot columns are all 0
    assert result[0, :4].tolist() == [0, 0, 0, 0]