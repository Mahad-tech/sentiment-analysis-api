import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest 
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

MOCK_POSITIVE = [{"label": "POSITIVE", "score": 0.9998}]
MOCK_NEGATIVE = [{"label": "NEGATIVE", "score": 0.9991}]

def get_client():
    mock_classifier = MagicMock()
    with patch("app.load_model", return_value=mock_classifier):
        from app import app
        return TestClient(app), mock_classifier

def test_health_endpoint():
    client, _ = get_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_positive_sentiment():
    client, mock_clf = get_client()
    mock_clf.return_value = MOCK_POSITIVE
    response = client.post("/predict", json={"text": "I love this product!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "POSITIVE"
    assert 0 <= data["score"] <= 1

def test_negative_sentiment():
    client, mock_clf = get_client()
    mock_clf.return_value = MOCK_NEGATIVE
    response = client.post("/predict", json={"text": "This is terrible."})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "NEGATIVE"
    assert 0 <= data["score"] <= 1

def test_empty_input_rejected():
    client, _ = get_client()
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422

def test_long_text_handled():
    client, mock_clf = get_client()
    mock_clf.return_value = MOCK_POSITIVE
    long_text = "This is great! " * 200
    response = client.post("/predict", json={"text": long_text})
    assert response.status_code == 200

def test_response_has_required_fields():
    client, mock_clf = get_client()
    mock_clf.return_value = MOCK_POSITIVE
    response = client.post("/predict", json={"text": "Amazing experience!"})
    data = response.json()
    assert "label" in data
    assert "score" in data
    assert data["label"] in ["POSITIVE", "NEGATIVE"]
