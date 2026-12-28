"""Tests d'intégration pour les routes de service de la Tâche 6."""
from fastapi.testclient import TestClient

from src.api.main import app


def test_health_model_info_and_prediction():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        info = client.get("/model-info")
        assert info.status_code == 200
        assert info.json()["selected_model"] == "struct_only"
        result = client.post("/predict", json={"structured": {
            "years_experience": 5, "degree_level": "master",
            "test_score": 82, "skill_match": 4}})
        assert result.status_code == 200
        assert result.json()["modalities_used"] == ["structured"]
        assert result.json()["missing_modalities"] == ["text"]
        before = client.get("/monitoring").json()
        assert before["samples"] == 1
        assert "Texte brut non stocké" in before["privacy"]
        assert client.get("/metrics").status_code == 200
        for _ in range(20):
            shifted = client.post("/predict", json={"structured": {
                "years_experience": 45, "degree_level": "phd",
                "test_score": 95, "skill_match": 7}})
            assert shifted.status_code == 200
        drift = client.get("/monitoring").json()
        assert drift["status"] == "alert"
        assert "mean_shift:years_experience" in drift["alerts"]


def test_invalid_structured_input_is_rejected():
    with TestClient(app) as client:
        result = client.post("/predict", json={"structured": {
            "years_experience": 80, "degree_level": "master",
            "test_score": 82, "skill_match": 4}})
        assert result.status_code == 422
