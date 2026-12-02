import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

@pytest.mark.parametrize(
    "field",
    ["sepal_length", "sepal_width", "petal_length", "petal_width"]
)
@pytest.mark.parametrize("invalid_value", [0, -1])
def test_non_positive_measurements(field, invalid_value):
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    payload[field] = invalid_value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
