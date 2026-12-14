# tests/test_preprocess.py

import numpy as np
import pandas as pd
import pytest

from final_project.preprocess import Transformer


CAT_COLS = ["city", "room_type"]
NUM_COLS = ["bedrooms", "dist"]


# Fake data: 3 listings.
# "lat" is not in CAT_COLS or NUM_COLS, so the Transformer must drop it.
@pytest.fixture
def listings():
    return pd.DataFrame({
        "city": ["paris", "barcelona", "paris"],
        "room_type": ["Private room", "Entire home/apt", "Entire home/apt"],
        "bedrooms": [1, 2, 3],
        "dist": [0.5, 1.5, 2.5],
        "lat": [48.8, 41.4, 48.9],
    })


# Creates the Transformer and fits it on the fake data.
# While fitting, the one-hot encoder learns the categories it has seen:
#   city      -> barcelona, paris
#   room_type -> Entire home/apt, Private room
@pytest.fixture
def fitted_transformer(listings):
    return Transformer(cat_cols=CAT_COLS, num_cols=NUM_COLS).fit(listings)


# The output is a numpy array with 6 columns, in this order
# (one-hot categories are sorted alphabetically):
#   col 0: is barcelona?   col 1: is paris?
#   col 2: is Entire?      col 3: is Private?
#   col 4: bedrooms        col 5: dist

def test_output_shape(fitted_transformer, listings):
    result = fitted_transformer.transform(listings)

    # 3 rows; 2 city + 2 room_type + 2 numeric = 6 columns ("lat" was dropped)
    assert result.shape == (3, 6)


def test_one_hot_encoding(fitted_transformer, listings):
    result = fitted_transformer.transform(listings)

    # Row 0 is paris + Private room -> [barcelona=0, paris=1, Entire=0, Private=1]
    # result[0, :4] means: row 0, columns 0 to 3
    assert result[0, :4].tolist() == [0, 1, 0, 1]


def test_numeric_columns_pass_through_unchanged(fitted_transformer, listings):
    result = fitted_transformer.transform(listings)

    # result[:, 4] means: all rows, column 4 -> must be exactly the original bedrooms
    np.testing.assert_array_equal(result[:, 4], listings["bedrooms"])

    # Column 5 must be exactly the original dist
    np.testing.assert_array_equal(result[:, 5], listings["dist"])


def test_unknown_category_is_encoded_as_zeros(fitted_transformer):
    # A new listing with a city and room type never seen during fit
    new_listing = pd.DataFrame({
        "city": ["madrid"],
        "room_type": ["Shared room"],
        "bedrooms": [1],
        "dist": [1.0],
        "lat": [40.4],
    })

    result = fitted_transformer.transform(new_listing)

    # It does not crash, and all 4 one-hot columns are 0
    # (important for the API: a user could send a city the model never saw)
    assert result[0, :4].tolist() == [0, 0, 0, 0]