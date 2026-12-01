
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model"] == "RandomForestClassifier"


def test_setosa_prediction():
    response = client.post(
        "/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }
    )

    assert response.status_code == 200
    assert response.json()["predicted_species"] == "setosa"
    assert response.json()["confidence"] > 0


def test_versicolor_prediction():
    response = client.post(
        "/predict",
        json={
            "sepal_length": 6.0,
            "sepal_width": 2.9,
            "petal_length": 4.5,
            "petal_width": 1.5
        }
    )

    assert response.status_code == 200
    assert response.json()["predicted_species"] == "versicolor"


def test_invalid_input():
    response = client.post(
        "/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5
        }
    )

    assert response.status_code == 422


def test_prediction_response_structure():
    response = client.post(
        "/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }
    )

    data = response.json()

    assert "predicted_species" in data
    assert "confidence" in data
    assert "probabilities" in data
    assert set(data["probabilities"].keys()) == {
        "setosa", "versicolor", "virginica"
    }
