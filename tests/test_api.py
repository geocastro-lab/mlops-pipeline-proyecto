from unittest.mock import MagicMock

import app.main as app_module
import numpy as np
from fastapi.testclient import TestClient

client = TestClient(app_module.app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_predict_endpoint_with_mock_model():
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([1])
    mock_model.predict_proba.return_value = np.array([[0.2, 0.8]])
    app_module.model = mock_model

    payload = {
        "edad": 32,
        "ingresos_mensuales": 22000.0,
        "deuda_actual": 3500.0,
        "historial_crediticio": 1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json() == {"prediction": 1, "probability": 0.8}
