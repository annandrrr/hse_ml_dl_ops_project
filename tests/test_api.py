import pytest
from fastapi.testclient import TestClient

from app import app
from train import save_pipeline


def test_predict_returns_pipeline_prediction(trained_pipeline, listings, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    save_pipeline(trained_pipeline)

    sample = listings.iloc[[0]]
    payload = sample.to_dict(orient="records")[0]
    expected_price = trained_pipeline.predict(sample)[0]

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["predicted_price"] == pytest.approx(expected_price)
