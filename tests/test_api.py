"""Tests d'intégration et de parité pour l'API Tâche 6 (GMU multimodale)."""
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import torch

from src.api.main import app
from src.data.dataset import MultimodalDataset
from src.engine import build_model
from src.preprocessing.inference_prep import encode_inference_inputs
from src.utils import load_params


def test_health_model_info_and_modalities():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        info = client.get("/model-info")
        assert info.status_code == 200
        assert info.json()["selected_model"] == "gmu"

        # 1. Requête complète (texte + structuré)
        full = client.post("/predict", json={
            "text": "Senior Python and pandas engineer with 5 years of experience and master degree.",
            "structured": {
                "years_experience": 5, "degree_level": "master",
                "test_score": 82, "skill_match": 4,
            },
        })
        assert full.status_code == 200
        assert full.json()["modalities_used"] == ["text", "structured"]
        assert full.json()["missing_modalities"] == []

        # 2. Texte absent (structuré seul)
        no_text = client.post("/predict", json={"structured": {
            "years_experience": 5, "degree_level": "master",
            "test_score": 82, "skill_match": 4,
        }})
        assert no_text.status_code == 200
        assert no_text.json()["modalities_used"] == ["structured"]
        assert no_text.json()["missing_modalities"] == ["text"]

        # 3. Structuré absent (texte seul)
        no_struct = client.post("/predict", json={
            "text": "Experienced software engineer skilled in python, sql, nlp and visualization.",
        })
        assert no_struct.status_code == 200
        assert no_struct.json()["modalities_used"] == ["text"]
        assert no_struct.json()["missing_modalities"] == ["structured"]

        before = client.get("/monitoring").json()
        assert before["samples"] == 3
        assert "Texte brut non stocké" in before["privacy"]
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "inference_latency_seconds_bucket" in metrics_resp.text
        assert "process_cpu_seconds_total" in metrics_resp.text
        for _ in range(20):
            shifted = client.post("/predict", json={"structured": {
                "years_experience": 45, "degree_level": "phd",
                "test_score": 95, "skill_match": 7,
            }})
            assert shifted.status_code == 200
        drift = client.get("/monitoring").json()
        assert drift["status"] == "alert"
        assert "mean_shift:years_experience" in drift["alerts"]
        assert "text_drift" in drift
        assert "missing_text_rate" in drift
        assert "missing_structured_rate" in drift


def test_invalid_inputs_rejected_and_counted_in_metrics():
    with TestClient(app) as client:
        # Aucune modalité fournie -> 422
        empty = client.post("/predict", json={})
        assert empty.status_code == 422

        # Valeur hors bornes -> 422
        bad = client.post("/predict", json={"structured": {
            "years_experience": 80, "degree_level": "master",
            "test_score": 82, "skill_match": 4,
        }})
        assert bad.status_code == 422

        metrics_text = client.get("/metrics").text
        assert "inference_errors_total 2" in metrics_text


def test_exported_model_non_regression_and_preprocessing_parity():
    p = load_params()
    test_df = pd.read_csv("data/processed/test.csv")
    ds = MultimodalDataset("test", p, train=False)
    ckpt = torch.load("models/task5_d/robust_gmu_seed0.pt", map_location="cpu", weights_only=False)
    pt_model = build_model(ckpt["cfg"], ds)
    pt_model.load_state_dict(ckpt["state"])
    pt_model.eval()

    with TestClient(app) as client:
        service = client.app.state.inference
        for idx in range(5):
            row = test_df.iloc[idx]
            structured_dict = {
                "years_experience": float(row["years_experience"]),
                "degree_level": str(row["degree_level"]),
                "test_score": None if pd.isna(row["test_score"]) else float(row["test_score"]),
                "skill_match": int(row["skill_match"]),
            }
            inputs, mask = encode_inference_inputs(
                str(row["text"]), structured_dict, service.text_pipeline, service.scaler, p
            )
            # Parité stricte du prétraitement entraînement vs inférence
            assert np.allclose(inputs["text"].numpy(), ds.t[idx : idx + 1].numpy(), atol=1e-5)
            assert np.allclose(inputs["structured"].numpy(), ds.s[idx : idx + 1].numpy(), atol=1e-5)

            # Non-régression : modèle exporté MLflow == checkpoint PyTorch
            with torch.inference_mode():
                prob_pt = float(torch.sigmoid(pt_model(inputs, mask)["logit"]).item())
                prob_mlflow = float(torch.sigmoid(service.model(inputs, mask)["logit"]).item())
            assert abs(prob_pt - prob_mlflow) < 1e-6
