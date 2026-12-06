import numpy as np


def test_pipeline_transforms_features_and_predicts(listings, trained_pipeline):
    sample = listings.iloc[[2, 0]].copy().reset_index(drop=True)
    sample.loc[1, "neighbourhood_cleansed"] = "New district"

    preprocessor = trained_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(sample)
    feature_names = preprocessor.get_feature_names_out().tolist()

    assert transformed.shape == (2, 13)

    bedroom_column = feature_names.index("numeric__bedrooms")
    assert transformed[0, bedroom_column] == listings["bedrooms"].median()

    district_columns = [
        i for i, name in enumerate(feature_names)
        if name.startswith("categorical__neighbourhood_cleansed_")
    ]
    assert len(district_columns) == 2
    assert transformed[1, district_columns].sum() == 0

    predictions = trained_pipeline.predict(sample)
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()
