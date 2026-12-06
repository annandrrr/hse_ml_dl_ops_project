import pickle

import numpy as np

from train import save_pipeline


def test_saved_pipeline_preserves_predictions(trained_pipeline, listings, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    expected = trained_pipeline.predict(listings)

    model_path = save_pipeline(trained_pipeline)
    assert model_path == tmp_path / "model.pkl"

    with model_path.open("rb") as file:
        loaded_pipeline = pickle.load(file)

    actual = loaded_pipeline.predict(listings)
    np.testing.assert_allclose(actual, expected)
