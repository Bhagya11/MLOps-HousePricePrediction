from pathlib import Path
from fastapi.testclient import TestClient
from src.train import train_model
from src.api import app

ROOT = Path(__file__).resolve().parents[1]

def setup_module():
    if not (ROOT / "artifacts" / "model.joblib").exists():
        train_model()

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_prediction():
    response = client.post("/predict", json={
        "area_sqft": 1500,
        "bedrooms": 3,
        "bathrooms": 2,
        "age_years": 5,
        "location": "urban"
    })
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_price"] > 0
    assert "model_version" in body

def test_invalid_area():
    response = client.post("/predict", json={
        "area_sqft": -10,
        "bedrooms": 3,
        "bathrooms": 2,
        "age_years": 5,
        "location": "urban"
    })
    assert response.status_code == 422
