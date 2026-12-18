# End-to-End MLOps Implementation – House Price Prediction

An end-to-end Machine Learning Operations (MLOps) project that demonstrates the complete lifecycle of a Machine Learning model, from dataset preparation and model training to experiment tracking, API deployment, Docker containerization, and CI/CD automation.

This project uses Python, Scikit-learn, MLflow, FastAPI, Docker, Pytest, Git, GitHub, and GitHub Actions.

**Project:** House Price Prediction  
**Model:** Random Forest Regressor  
**Python Version:** 3.11  
**Environment:** Anaconda  
**Deployment:** FastAPI + Docker

---

## 1. Project Overview

The objective of this project is to implement an end-to-end MLOps pipeline for predicting house prices based on property characteristics.

The application accepts the following input features:

- Area in square feet
- Number of bedrooms
- Number of bathrooms
- Property age
- Location

A trained Random Forest regression model predicts the estimated house price.

The project demonstrates how a machine learning model can be trained, tracked, saved, served through an API, and deployed inside a Docker container.

## 2. MLOps Architecture

The implemented workflow follows this architecture:

```text
                House Price Dataset
                         |
                         v
                 Data Validation
                         |
                         v
                 Data Preprocessing
                         |
                         v
                  Model Training
                         |
                         v
                Random Forest Model
                         |
                         v
                Model Evaluation
                  MAE, RMSE, R2
                         |
                         v
                 MLflow Tracking
                         |
                         v
                 Model Persistence
                    Joblib
                         |
                         v
                  FastAPI Service
                         |
                         v
                  Docker Image
                         |
                         v
                 Docker Container
                         |
                         v
                  Prediction API
                         |
                         v
                GitHub / CI Pipeline
```

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| Anaconda | Environment management |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Random Forest | Regression model |
| MLflow | Experiment tracking |
| Joblib | Model serialization |
| FastAPI | REST API development |
| Uvicorn | API server |
| Docker | Containerization |
| Pytest | Automated testing |
| Git | Version control |
| GitHub | Source code hosting |
| GitHub Actions | CI/CD automation |

## 4. Project Structure

```text
MLOPS/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   └── house_prices.csv
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── train.py
│   └── api.py
│
├── tests/
│   └── test_project.py
│
├── artifacts/
│   ├── model.joblib
│   └── model_metadata.json
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── Makefile
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

Generated artifacts and the local MLflow database are excluded from Git tracking.

## 5. Step 1 – Create a Python Environment

Anaconda was used to create an isolated Python environment for the project.

Open Anaconda Prompt and execute:

```bash
conda create -n mlops python=3.11 -y
```

Activate the environment:

```bash
conda activate mlops
```

Verify the Python version:

```bash
python --version
```

Expected:

```text
Python 3.11.x
```

Navigate to the project directory:

```bash
cd C:\Users\chand\Desktop\Projects\MLOPS
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

## 6. Step 2 – Dataset Preparation and Validation

The project uses a sample synthetic house-price dataset.

Dataset location:

```text
data/house_prices.csv
```

Input features:

```python
FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "location"
]

TARGET = "price"
```

The data processing module performs:

1. Dataset loading using Pandas.
2. Required column validation.
3. Missing value validation.
4. Feature and target separation.
5. Preparation of data for model training.

Implementation file:

```text
src/data.py
```

## 7. Step 3 – Machine Learning Model Training

The Random Forest Regression algorithm is used to predict house prices.

Training is implemented in:

```text
src/train.py
```

Execute:

```bash
python -m src.train
```

The training pipeline performs:

1. Loading the dataset.
2. Data validation.
3. Feature preprocessing.
4. Train-test splitting.
5. Random Forest model training.
6. Prediction on the test dataset.
7. Model evaluation.
8. MLflow experiment logging.
9. Model serialization using Joblib.
10. Metadata generation.

### Model Evaluation Metrics

The model is evaluated using:

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted values.

**Root Mean Squared Error (RMSE)**

Measures prediction error while penalizing larger errors.

**R-squared (R²)**

Measures how much of the variation in the target variable is explained by the model.

### Initial Experiment Results

| Metric | Observed Value |
|---|---:|
| MAE | 784072.66 |
| RMSE | 1031875.07 |
| R² | 0.99937 |

These are results from the initial synthetic dataset experiment. They should not be interpreted as evidence of real-world predictive performance.

## 8. Step 4 – MLflow Experiment Tracking

MLflow is integrated to track machine learning experiments.

It records:

- Experiment name
- Run ID
- Model parameters
- Evaluation metrics
- Model artifacts

Experiment name:

```text
house-price-prediction
```

### SQLite Tracking Backend

The project uses SQLite as the MLflow tracking backend.

Configuration in `src/train.py`:

```python
mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment(
    "house-price-prediction"
)
```

### Start MLflow UI

Open a second terminal, activate the environment and navigate to the project directory.

Execute:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open:

http://127.0.0.1:5000

The MLflow dashboard displays the experiment runs, parameters, metrics, and logged models.

Note: The SQLite database is local and excluded from Git tracking.

## 9. Step 5 – Model Persistence

The trained model is saved using Joblib.

Generated files:

```text
artifacts/
│
├── model.joblib
└── model_metadata.json
```

The metadata records information such as:

- Model name
- Model version
- MLflow run ID
- Input features
- Evaluation metrics

Example metadata:

```json
{
  "model_name": "house-price-random-forest",
  "model_version": "1.0.0",
  "mlflow_run_id": "your-mlflow-run-id",
  "features": [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "location"
  ],
  "metrics": {
    "mae": 784072.66,
    "rmse": 1031875.07,
    "r2": 0.99937
  }
}
```

## 10. Step 6 – FastAPI Model Deployment

FastAPI is used to expose the trained machine learning model through REST API endpoints.

Implementation file:

```text
src/api.py
```

Start the application:

```bash
uvicorn src.api:app --reload
```

The API runs at:

```text
http://127.0.0.1:8000
```

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Application health check |
| POST | `/predict` | House price prediction |
| GET | `/docs` | Interactive Swagger documentation |

### Test the Prediction API

Open:

http://127.0.0.1:8000/docs

Select:

```text
POST /predict
```

Click **Try it out** and provide the following JSON:

```json
{
  "area_sqft": 1500,
  "bedrooms": 3,
  "bathrooms": 2,
  "age_years": 5,
  "location": "urban"
}
```

Click **Execute**.

### Successful API Response

The following response was obtained during testing:

```json
{
  "predicted_price": 70451849.36,
  "model_version": "1.0.0"
}
```

HTTP response:

```text
200 OK
```

This confirms that the API successfully loaded the trained model and generated a prediction.

## 11. Step 7 – Docker Containerization

Docker is used to package the application and its dependencies into a portable container.

Docker Desktop was installed on Windows.

Verify installation:

```bash
docker --version
```

### Build Docker Image

From the project root directory:

```bash
docker build -t mlops-house-price:v1 .
```

Verify the image:

```bash
docker images
```

### Run Docker Container

```bash
docker run -d -p 8000:8000 --name house-price-api mlops-house-price:v1
```

### Verify Running Container

```bash
docker ps
```

The container was successfully started with:

```text
Container Name: house-price-api
Image: mlops-house-price:v1
Host Port: 8000
Container Port: 8000
Status: Up
```

### Test Dockerized Application

Open:

http://127.0.0.1:8000/docs

Execute the same POST `/predict` request.

The application successfully returned:

```json
{
  "predicted_price": 70451849.36,
  "model_version": "1.0.0"
}
```

HTTP response:

```text
200 OK
```

This verifies that the prediction API works inside the Docker container.

### Useful Docker Commands

```bash
docker ps
docker images
docker logs house-price-api
docker stop house-price-api
docker start house-price-api
docker rm -f house-price-api
```

## 12. Step 8 – Git Version Control

Git was used to manage and version the MLOps project.

Initialize the repository:

```bash
git init
```

Stage project files:

```bash
git add .
```

Create the initial commit:

```bash
git commit -m "Initial MLOps implementation"
```

Set the main branch:

```bash
git branch -M main
```

Configure the GitHub remote:

```bash
git remote add origin https://github.com/Bhagya11/MLOps-HousePricePrediction.git
```

If the remote already exists, update it using:

```bash
git remote set-url origin https://github.com/Bhagya11/MLOps-HousePricePrediction.git
```

Verify the remote:

```bash
git remote -v
```

GitHub CLI was installed and used for GitHub authentication:

```bash
gh auth login
```

Verify authentication:

```bash
gh auth status
```

Push the project:

```bash
git push -u origin main
```

## 13. Step 9 – GitHub Actions CI/CD

GitHub Actions is configured to automate the project's testing and Docker image build process.

Workflow file:

```text
.github/workflows/ci.yml
```

The CI workflow is configured to run on pushes and pull requests.

The intended workflow includes:

1. Checkout the repository.
2. Set up Python 3.11.
3. Install project dependencies.
4. Execute automated tests.
5. Build the Docker image.

To check workflow execution:

1. Open the GitHub repository.
2. Select the Actions tab.
3. Open the MLOps CI workflow.
4. Inspect the job execution logs.
5. Verify the workflow result.

GitHub repository:

https://github.com/Bhagya11/MLOps-HousePricePrediction

Note: The workflow configuration is included in the repository. Successful CI execution must be verified in the GitHub Actions dashboard.

## 14. Step 10 – Automated Testing

Pytest is used for automated testing.

Test implementation:

```text
tests/test_project.py
```

Execute:

```bash
pytest -q
```

This runs the project's automated tests.

The tests help verify the project functionality and API behavior.

## 15. Complete Implementation Summary

| MLOps Component | Technology | Implementation |
|---|---|---|
| Environment management | Anaconda | Python 3.11 environment |
| Data processing | Pandas | Implemented |
| Model development | Scikit-learn | Implemented |
| Model evaluation | MAE, RMSE, R² | Implemented |
| Experiment tracking | MLflow + SQLite | Implemented |
| Model persistence | Joblib | Implemented |
| API development | FastAPI | Implemented |
| API testing | Swagger UI | Successfully tested |
| Containerization | Docker | Successfully tested |
| Version control | Git | Initial commit created |
| Source code hosting | GitHub | Repository configured |
| Automated testing | Pytest | Test suite included |
| CI/CD | GitHub Actions | Workflow configured; execution to be verified |

## 16. Future Enhancements

The following features can extend this educational MLOps project toward production readiness:

1. **Data Versioning:** Integrate DVC for dataset version management.
2. **Model Registry:** Implement model registration, approval, and version management.
3. **Model Monitoring:** Integrate Evidently AI to monitor data drift and model performance.
4. **Pipeline Orchestration:** Use Apache Airflow for scheduled training workflows.
5. **CI/CD Automation:** Extend GitHub Actions to automate testing, image publishing, and deployment.
6. **Cloud Deployment:** Deploy the Dockerized API using AWS, Azure, or another cloud platform.
7. **Security:** Implement API authentication, secrets management, and access control.
8. **Automated Retraining:** Trigger retraining after validated data and model-quality checks.

## 17. Conclusion

This project demonstrates an end-to-end educational MLOps workflow for a house-price prediction application.

It covers the complete process of developing a machine learning model, tracking experiments with MLflow, saving the model, deploying it using FastAPI, containerizing the application using Docker, and managing the source code through Git and GitHub.

The project provides a practical foundation for understanding how machine learning models can be operationalized and maintained through MLOps practices.

---

**Author:** Bhagya Lakshmi Polavarapu

**GitHub Repository:** https://github.com/Bhagya11/MLOps-HousePricePrediction
