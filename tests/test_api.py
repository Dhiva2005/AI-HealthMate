
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200


def test_symptoms_endpoint():
    response = client.get("/symptoms")
    assert response.status_code == 200


def test_predict_valid_symptoms():
    response = client.post(
        "/predict",
        json={"symptoms": ["fever", "headache", "vomiting"]}
    )

    assert response.status_code == 200

    data = response.json()

    assert "predicted_disease" in data
    assert "model_score" in data
    assert "top_predictions" in data
    assert "recognized_symptoms" in data
    assert "description" in data


def test_predict_missing_symptoms():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_prediction_score_is_valid():
    response = client.post(
        "/predict",
        json={"symptoms": ["fever", "headache", "vomiting"]}
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["model_score"] <= 100
    assert data["confidence_level"] in ["low", "medium", "high"]


def test_unrecognized_symptom_is_rejected():
    response = client.post(
        "/predict",
        json={"symptoms": ["xyzabc"]}
    )

    # All supplied symptoms are unrecognized.
    assert response.status_code == 400


def test_duplicate_symptoms_do_not_crash():
    response = client.post(
        "/predict",
        json={"symptoms": ["fever", "fever", "headache"]}
    )

    assert response.status_code == 200

    data = response.json()

    assert "predicted_disease" in data
    assert "recognized_symptoms" in data
