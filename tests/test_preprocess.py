import pandas as pd
from airbnb_pricing.preprocess import Transformer


def test_transformer_encodes_and_drops_columns():
    listings = pd.DataFrame({
        "city": ["paris", "barcelona"],
        "room_type": ["Private room", "Entire home/apt"],
        "bedrooms": [1, 2],
        "lat": [48.8, 41.4],  # not listed in cat_cols or num_cols: must be dropped
    })

    result = Transformer(cat_cols=["city", "room_type"], num_cols=["bedrooms"]).fit(listings).transform(listings)

    # Columns: [barcelona, paris, Entire home/apt, Private room, bedrooms]
    # Row 0: paris + Private room + 1 bedroom | Row 1: barcelona + Entire home/apt + 2 bedrooms
    assert result.tolist() == [[0, 1, 0, 1, 1],
                               [1, 0, 1, 0, 2]]


def test_transformer_ignores_unknown_category():
    train = pd.DataFrame({"city": ["paris"], "room_type": ["Private room"], "bedrooms": [1]})
    new = pd.DataFrame({"city": ["madrid"], "room_type": ["Shared room"], "bedrooms": [3]})

    result = Transformer(cat_cols=["city", "room_type"], num_cols=["bedrooms"]).fit(train).transform(new)

    # Unseen city and room type do not crash: their one-hot columns are 0
    # Columns: [paris, Private room, bedrooms]
    assert result.tolist() == [[0, 0, 3]]