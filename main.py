from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.datasets import load_iris

# Project paths
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "iris_rf.joblib"

# Load class names
iris = load_iris()
class_names = iris.target_names

# Load the previously trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}. "
        "Run python training/train.py first."
    )

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Iris ML Prediction API",
    description="MLflow-trained Random Forest model served using FastAPI",
    version="2.0.0"
)


class FlowerInput(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/")
def home():
    return {
        "message": "Iris ML API is running",
        "version": "2.0.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "RandomForestClassifier",
        "model_source": "models/iris_rf.joblib"
    }


@app.post("/predict")
def predict(data: FlowerInput):
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    return {
        "predicted_species": str(class_names[prediction]),
        "confidence": round(float(max(probabilities)) * 100, 2),
        "probabilities": {
            str(class_names[i]): round(float(probabilities[i]) * 100, 2)
            for i in range(len(class_names))
        }
    }
