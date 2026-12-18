from pathlib import Path
import pandas as pd

FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "location"]
TARGET = "price"

def load_dataset(path: str | Path = "data/house_prices.csv") -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[required].isnull().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    if (df["area_sqft"] <= 0).any() or (df[TARGET] <= 0).any():
        raise ValueError("Area and price must be positive.")
    return df[required].copy()
