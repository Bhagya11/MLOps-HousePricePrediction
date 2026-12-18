from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
METADATA_PATH = ROOT / "artifacts" / "model_metadata.json"

app = FastAPI(
    title="House Price Prediction API",
    description="Educational MLOps model-serving example.",
    version="1.0.0",
)

class HouseFeatures(BaseModel):
    area_sqft: float = Field(gt=0, examples=[1500])
    bedrooms: int = Field(ge=0, le=20, examples=[3])
    bathrooms: float = Field(ge=0, le=20, examples=[2])
    age_years: float = Field(ge=0, le=200, examples=[5])
    location: str = Field(min_length=1, examples=["urban"])

@app.get("/")
def root():
    return {"message": "House Price Prediction API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}

def get_model():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model artifact missing. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_PATH)

@app.post("/predict")
def predict(features: HouseFeatures):
    model = get_model()
    row = pd.DataFrame([features.model_dump()])
    prediction = float(model.predict(row)[0])
    version = "local-artifact"
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        version = metadata.get("model_version", version)
    return {"predicted_price": round(prediction, 2), "model_version": version}
