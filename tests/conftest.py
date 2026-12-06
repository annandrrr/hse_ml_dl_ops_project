import pandas as pd
import pytest

from train import build_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame({
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54, 51.55],
        "longitude": [-0.10, -0.11, -0.12, -0.13, -0.14, -0.15],
        "accommodates": [2, 4, 1, 3, 2, 5],
        "bathrooms": [1, 2, 1, 1, 1, 2],
        "bedrooms": [1, 2, None, 2, 1, 3],
        "beds": [1, 2, 1, 2, 1, 3],
        "minimum_nights": [2, 3, 1, 2, 1, 4],
        "neighbourhood_cleansed": ["Camden", "Brent", "Camden", "Brent", "Camden", "Brent"],
        "property_type": ["Flat", "House", "Flat", "House", "Flat", "House"],
        "room_type": ["Entire home/apt", "Private room"] * 3,
    })


@pytest.fixture
def trained_pipeline(listings):
    pipeline = build_pipeline()
    pipeline.set_params(model__n_estimators=3, model__n_jobs=1)
    prices = [110.0, 180.0, 85.0, 150.0, 120.0, 210.0]
    return pipeline.fit(listings, prices)
