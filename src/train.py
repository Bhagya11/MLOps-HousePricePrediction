from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FEATURES, TARGET, load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "house_prices.csv"
ARTIFACT_DIR = ROOT / "artifacts"

def build_pipeline() -> Pipeline:
    numeric = ["area_sqft", "bedrooms", "bathrooms", "age_years"]
    categorical = ["location"]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return Pipeline([
        ("preprocessor", prep),
        ("model", RandomForestRegressor(
            n_estimators=160, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )),
    ])

def train_model(data_path: str | Path = DATA_PATH, artifact_dir: str | Path = ARTIFACT_DIR):
    df = load_dataset(data_path)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = build_pipeline()

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("house-price-prediction")
    with mlflow.start_run() as run:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
        }
        mlflow.log_params({
            "algorithm": "RandomForestRegressor",
            "n_estimators": 160,
            "max_depth": 12,
            "test_size": 0.2,
            "random_state": 42,
        })
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
    sk_model=model,
    name="house_price_model",
    skops_trusted_types=[
        "numpy.dtype",
        "sklearn.tree._tree.Tree"
    ]
)

        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, artifact_dir / "model.joblib")
        metadata = {
            "model_name": "house-price-random-forest",
            "model_version": "1.0.0",
            "mlflow_run_id": run.info.run_id,
            "features": FEATURES,
            "metrics": metrics,
        }
        (artifact_dir / "model_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        print(json.dumps(metadata, indent=2))
        return model, metrics

if __name__ == "__main__":
    train_model()
