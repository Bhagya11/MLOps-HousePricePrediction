.PHONY: install train api test mlflow
install:
	python -m pip install -r requirements.txt
train:
	python -m src.train
api:
	uvicorn src.api:app --reload
test:
	pytest -q
mlflow:
	mlflow ui --backend-store-uri ./mlruns --port 5000
