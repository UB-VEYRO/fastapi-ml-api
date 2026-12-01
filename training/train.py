from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split

# Project paths
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Use SQLite instead of the legacy file-store backend
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Iris-Classification")

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(
        y_test, predictions, average="macro"
    ),
    "recall": recall_score(
        y_test, predictions, average="macro"
    ),
    "f1_score": f1_score(
        y_test, predictions, average="macro"
    )
}

# Save locally and log experiment
model_path = MODEL_DIR / "iris_rf.joblib"
joblib.dump(model, model_path)

with mlflow.start_run(run_name="RandomForest-Iris") as run:
    mlflow.log_params({
        "model": "RandomForestClassifier",
        "n_estimators": 100,
        "max_depth": 5,
        "test_size": 0.2,
        "random_state": 42
    })

    mlflow.log_metrics(metrics)

    signature = infer_signature(X_test, predictions)

    mlflow.sklearn.log_model(
        sk_model=model,
        name="iris-random-forest",
        signature=signature,
        input_example=X_test[:5],
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

    print("\n========== TRAINING RESULTS ==========")
    print("Experiment: Iris-Classification")
    print("Run ID:", run.info.run_id)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nModel saved:", model_path)
    print("MLflow database:", ROOT / "mlflow.db")
    print("\nTraining completed successfully!")
