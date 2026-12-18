# Complete MLOps Starter Project — House Price Prediction

A runnable end-to-end MLOps learning project using Python, scikit-learn, MLflow,
FastAPI, Docker, pytest, and GitHub Actions. It uses a small synthetic dataset so
you can run it immediately without downloading data.

> This is an educational starter implementation, not a production-hardened system.
> Before production use, add authentication, secrets management, access controls,
> data governance, model approval, observability, and deployment infrastructure.

## Architecture

CSV data → validation/preprocessing → model training → MLflow experiment tracking
→ saved model artifact → FastAPI prediction service → tests/CI → Docker packaging.

## 1. Requirements

- Python 3.10 or 3.11
- Git (optional, for version control)
- Docker Desktop (optional, for container execution)

## 2. Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Train the model

From the project root:

```bash
python -m src.train
```

This command:
- loads `data/house_prices.csv`;
- checks required columns and missing values;
- creates a preprocessing + Random Forest pipeline;
- evaluates the held-out test set using MAE, RMSE and R²;
- logs parameters, metrics and the model to MLflow;
- writes the deployable pipeline to `artifacts/model.joblib`;
- writes metadata to `artifacts/model_metadata.json`.

## 4. View experiment tracking

In a second terminal, from the project root:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000

Each training run is recorded in the `house-price-prediction` experiment.
The local MLflow store is for learning; use a managed/secured tracking server
and artifact store for a team or production deployment.

## 5. Run the prediction API

Train the model first, then:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

Open:
- API health: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"area_sqft":1500,"bedrooms":3,"bathrooms":2,"age_years":5,"location":"urban"}'
```

Example response:

```json
{"predicted_price":  ... ,"model_version":"local-artifact"}
```

## 6. Run tests

```bash
pytest -q
```

The API tests train a temporary model automatically if the artifact is absent.

## 7. Run with Docker

Build:

```bash
docker build -t mlops-house-price:1.0 .
```

Run:

```bash
docker run --rm -p 8000:8000 mlops-house-price:1.0
```

Then open http://127.0.0.1:8000/docs.

## 8. DVC data versioning (optional)

DVC is included as an optional dependency. Initialize it in your own Git repository:

```bash
git init
dvc init
dvc add data/house_prices.csv
git add .gitignore data/house_prices.csv.dvc .dvc/
git commit -m "Track dataset with DVC"
```

The `.dvc` file tracks the data artifact; configure a remote (S3, Azure Blob, SSH, etc.)
before sharing data between machines. Do not commit private or sensitive datasets.

## 9. CI with GitHub Actions

The workflow in `.github/workflows/ci.yml` installs dependencies, runs tests,
and builds the Docker image on pushes and pull requests. It does not deploy to
a cloud environment; deployment requires your cloud account, credentials,
environment configuration, and an explicit release workflow.

## Project structure

```text
mlops_complete_project/
├── data/house_prices.csv
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── train.py
│   └── api.py
├── tests/test_project.py
├── artifacts/                 # created by training
├── .github/workflows/ci.yml
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Troubleshooting

- `Model artifact not found`: run `python -m src.train` before starting the API.
- MLflow UI shows no runs: ensure training was run from the project root and use
  `--backend-store-uri ./mlruns`.
- PowerShell blocks activation: run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
- Port already in use: change `8000` or `5000` in the commands.

## Next steps toward production

1. Replace synthetic data with a permitted, documented dataset.
2. Add data schemas and stronger validation (e.g. Pandera or Great Expectations).
3. Track datasets with DVC and use a remote artifact store.
4. Add model approval gates and a model registry workflow.
5. Add drift/performance monitoring with labeled production data.
6. Add authentication, rate limiting, TLS, structured logs and secrets management.
7. Deploy to a managed platform; add rollback and staged/canary releases.
8. Schedule retraining only after data validation and model-quality checks.
