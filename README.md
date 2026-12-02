# Iris ML Prediction API

[![CI/CD Pipeline](https://github.com/UB-VEYRO/fastapi-ml-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/UB-VEYRO/fastapi-ml-api/actions/workflows/ci.yml)

A machine learning prediction API built with **Python, FastAPI, Scikit-learn, Docker, MLflow and GitHub Actions**. The application uses a trained Random Forest classifier to predict Iris flower species from four measurements.

## Live Deployment

**Production API:** https://iris-ml-api-r5fm.onrender.com

- [API Home](https://iris-ml-api-r5fm.onrender.com/)
- [Health Check](https://iris-ml-api-r5fm.onrender.com/health)
- [Interactive Swagger Documentation](https://iris-ml-api-r5fm.onrender.com/docs)

## Features

- Random Forest classification for Iris flower prediction.
- REST API built with FastAPI.
- Input validation using Pydantic.
- Prediction confidence and class probabilities.
- Model serialization using Joblib.
- ML experiment tracking using MLflow.
- Docker containerization and Docker Compose.
- Automated API testing with Pytest.
- Docker health checks.
- GitHub Actions CI/CD pipeline.
- Docker image publishing to GitHub Container Registry.
- Public deployment on Render.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.12 |
| API Framework | FastAPI |
| Machine Learning | Scikit-learn |
| ML Algorithm | Random Forest Classifier |
| Data Processing | NumPy |
| Model Serialization | Joblib |
| Experiment Tracking | MLflow |
| Data Validation | Pydantic |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Orchestration | Docker Compose |
| CI/CD | GitHub Actions |
| Container Registry | GitHub Container Registry |
| Cloud Deployment | Render |

## Project Structure

```text
fastapi-ml-api/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── models/
│   └── iris_rf.joblib
│
├── tests/
│   ├── test_api.py
│   └── test_validation.py
│
├── training/
│   └── train.py
│
├── main.py
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
├── requirements-train.txt
├── .dockerignore
└── .gitignore
```

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone git@github.com:UB-VEYRO/fastapi-ml-api.git
cd fastapi-ml-api
```

Alternatively, use HTTPS:

```bash
git clone https://github.com/UB-VEYRO/fastapi-ml-api.git
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install development dependencies

```bash
python -m pip install -r requirements-dev.txt
```

### 4. Run the API

The trained model must exist at `models/iris_rf.joblib`.

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://localhost:8000/docs
```

## Model Training

Install the training dependencies:

```bash
python -m pip install -r requirements-train.txt
```

Train the Random Forest model:

```bash
python training/train.py
```

The training script uses the Iris dataset, evaluates the model and saves the trained model to:

```text
models/iris_rf.joblib
```

It also records experiment parameters and evaluation metrics in MLflow.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | API health status |
| POST | `/predict` | Predict Iris flower species |
| GET | `/docs` | Interactive Swagger documentation |

### Prediction Request

**POST** `/predict`

Example JSON:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

### Prediction Response

```json
{
  "predicted_species": "setosa",
  "confidence": 100.0,
  "probabilities": {
    "setosa": 100.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

The prediction and confidence values above are an example result for the supplied measurements.

## Automated Testing

Run the complete test suite:

```bash
python -m pytest -v
```

The project currently contains 13 passing tests covering:

- API health endpoint.
- Setosa and Versicolor predictions.
- Missing input validation.
- Prediction response structure.
- Zero and negative measurements across all four input fields.

## Docker Deployment

### Build and start

```bash
docker compose up -d --build
```

### Check container status

```bash
docker compose ps
```

### View logs

```bash
docker compose logs -f
```

### Stop the service

```bash
docker compose stop
```

### Restart the service

```bash
docker compose start
```

## Docker Image

The application image is publicly available through GitHub Container Registry.

**Image:**

```text
ghcr.io/ub-veyro/fastapi-ml-api:latest
```

Pull the image:

```bash
docker pull ghcr.io/ub-veyro/fastapi-ml-api:latest
```

## CI/CD Pipeline

GitHub Actions automatically runs the following workflow when changes are pushed to the `main` branch or a pull request targets `main`:

1. Checkout repository.
2. Configure Python 3.12.
3. Install development dependencies.
4. Run automated tests.
5. Set up Docker Buildx.
6. Authenticate with GitHub Container Registry.
7. Build and publish Docker images.

[View GitHub Actions](https://github.com/UB-VEYRO/fastapi-ml-api/actions)

## Production Deployment

The application is publicly deployed on Render using its published Docker image.

**Live URL:** https://iris-ml-api-r5fm.onrender.com

The deployment uses:
- Docker image from GHCR.
- Uvicorn on port 10000.
- `/health` as the health-check endpoint.

## Project Information

**Repository:** [UB-VEYRO/fastapi-ml-api](https://github.com/UB-VEYRO/fastapi-ml-api)

**Developer:** Uday Behra

**Project Type:** Machine Learning API / MLOps Demonstration

**License:** Not yet specified.

---

*Built with Python, FastAPI, Scikit-learn and Docker.*
