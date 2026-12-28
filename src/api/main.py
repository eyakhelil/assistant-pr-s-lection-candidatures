"""API d'inférence du prototype Tâche 6."""
from contextlib import asynccontextmanager
import os
import time
from collections import deque
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import yaml
from fastapi import FastAPI, HTTPException, Request
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from src.data.dataset import CONT, STRUCT_COLS, fit_scaler, struct_frame
from src.utils import load_params


def settings():
    p = load_params()
    serving = yaml.safe_load(open("configs/serving.yaml", encoding="utf-8"))
    return p, serving


class StructuredInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    years_experience: float = Field(ge=0, le=50)
    degree_level: Literal["none", "bachelor", "master", "phd"]
    test_score: float | None = Field(default=None, ge=0, le=100)
    skill_match: int = Field(ge=0, le=8)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str | None = None
    structured: StructuredInput


class PredictResponse(BaseModel):
    prediction: Literal["class_0", "class_1"]
    confidence: float
    modalities_used: list[str]
    modalities_ignored: list[str]
    missing_modalities: list[str]
    model_version: str
    latency_ms: float


class InferenceService:
    def __init__(self):
        p, self.serving = settings()
        self.p = p
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", p["mlflow"]["tracking_uri"])
        mlflow.set_tracking_uri(tracking_uri)
        model_name = os.getenv("MODEL_NAME", self.serving["model_name"])
        alias = os.getenv("MODEL_ALIAS", self.serving["model_alias"])
        model_uri = os.getenv("MODEL_URI", f"models:/{model_name}@{alias}")
        load_uri = model_uri
        if "@" in model_uri:
            registered = MlflowClient().get_model_version_by_alias(model_name, alias)
            self.version = str(registered.version)
            # A model registered on Windows may store a file:C:/... artifact URI.
            # In Docker the same run directory is mounted at /app/mlruns.
            source = registered.source.replace("\\", "/")
            if "/mlruns/" in source:
                relative = source.split("/mlruns/", 1)[1]
                container_path = Path("/app/mlruns") / relative
                if container_path.exists():
                    load_uri = str(container_path)
        else:
            self.version = model_uri.rsplit("/", 1)[-1]
        self.model = mlflow.pytorch.load_model(load_uri, map_location="cpu")
        self.model.eval()
        self.model_name = model_name
        self.model_uri = model_uri
        self.scaler = fit_scaler(p)
        self.request_count = 0
        self.error_count = 0
        self.latency_sum_seconds = 0.0
        self.monitor_rows = deque(maxlen=int(self.serving["monitor_window"]))
        self.train_positive_rate = float(pd.read_csv("data/processed/train.csv")["label"].mean())

    def encode_structured(self, payload: StructuredInput):
        row = pd.DataFrame([{
            "years_experience": payload.years_experience,
            "degree_level": payload.degree_level,
            "test_score": payload.test_score,
            "has_test": int(payload.test_score is not None),
            "skill_match": payload.skill_match,
        }])
        frame = struct_frame(row, self.p["structured"]["degrees"])
        for column in CONT:
            frame[column] = (frame[column] - self.scaler["mean"][column]) / self.scaler["std"][column]
        frame["test_score"] = frame["test_score"].fillna(0.0)
        values = frame[STRUCT_COLS].to_numpy(dtype=np.float32)
        return torch.as_tensor(values)

    def predict(self, payload: PredictRequest):
        started = time.perf_counter()
        structured = self.encode_structured(payload.structured)
        mask = {"text": torch.ones(1), "structured": torch.ones(1)}
        # struct_only ignores text; retain an empty placeholder for the model's input contract.
        text = torch.zeros((1, int(self.p["embed"]["dim"])), dtype=torch.float32)
        with torch.inference_mode():
            output = self.model({"text": text, "structured": structured}, mask)
            probability = float(torch.sigmoid(output["logit"]).item())
        self.monitor_rows.append({
            "years_experience": float(payload.structured.years_experience),
            "degree_idx": float(self.p["structured"]["degrees"].index(payload.structured.degree_level)),
            "test_score": payload.structured.test_score,
            "skill_match": float(payload.structured.skill_match),
            "has_test": int(payload.structured.test_score is not None),
            "prediction_positive": int(probability >= 0.5),
            "confidence": max(probability, 1 - probability),
            "text_present": int(payload.text is not None),
        })
        latency_ms = (time.perf_counter() - started) * 1000
        self.request_count += 1
        self.latency_sum_seconds += latency_ms / 1000
        return PredictResponse(
            prediction="class_1" if probability >= 0.5 else "class_0",
            confidence=max(probability, 1 - probability),
            modalities_used=["structured"],
            modalities_ignored=["text"],
            missing_modalities=["text"] if payload.text is None else [],
            model_version=self.version,
            latency_ms=latency_ms,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.inference = InferenceService()
    yield


app = FastAPI(title="Projet 6 — API multimodale", version="0.1.0", lifespan=lifespan)


def get_service(request: Request) -> InferenceService:
    service = getattr(request.app.state, "inference", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return service


@app.get("/health")
def health(request: Request):
    service = get_service(request)
    return {"status": "ok", "model_loaded": True, "model_version": service.version}


@app.get("/model-info")
def model_info(request: Request):
    service = get_service(request)
    metrics = yaml.safe_load(open("reports/task5_f/final_metrics.json", encoding="utf-8"))
    return {"model_name": service.model_name, "model_uri": service.model_uri,
            "model_version": service.version, "selected_model": metrics["selected_model"],
            "validation_auc": metrics["validation_auc_selected"],
            "test_auc_phase_d_mean": metrics["test_auc_phase_d_mean_3_seeds"],
            "model_card": "reports/task5_f/MODEL_CARD.md",
            "warning": "Prototype sur cible synthétique; usage de recrutement réel non validé."}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    service = get_service(request)
    if payload.text is not None and len(payload.text) > service.serving["max_text_chars"]:
        service.error_count += 1
        raise HTTPException(status_code=422, detail="Texte trop long")
    try:
        return service.predict(payload)
    except Exception as exc:
        service.error_count += 1
        raise HTTPException(status_code=422, detail="Entrée structurée invalide") from exc


@app.get("/metrics", response_class=None)
def metrics(request: Request):
    service = get_service(request)
    average = service.latency_sum_seconds / service.request_count if service.request_count else 0.0
    body = ("# TYPE inference_requests_total counter\n"
            f"inference_requests_total {service.request_count}\n"
            "# TYPE inference_errors_total counter\n"
            f"inference_errors_total {service.error_count}\n"
            "# TYPE inference_latency_seconds_sum counter\n"
            f"inference_latency_seconds_sum {service.latency_sum_seconds:.9f}\n"
            "# TYPE inference_latency_seconds_average gauge\n"
            f"inference_latency_seconds_average {average:.9f}\n")
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4")


@app.get("/monitoring")
def monitoring(request: Request):
    """Aggregated drift snapshot. Only numerical summaries are returned; no input text is stored."""
    service = get_service(request)
    rows = list(service.monitor_rows)
    n = len(rows)
    if n == 0:
        return {"status": "insufficient_data", "samples": 0,
                "minimum_samples": service.serving["monitor_min_samples"], "alerts": [],
                "privacy": "Texte brut non stocké; fenêtre numérique en mémoire uniquement."}
    batch = pd.DataFrame(rows)
    alerts, drift = [], {}
    min_n = int(service.serving["monitor_min_samples"])
    if n >= min_n:
        for col in ("years_experience", "degree_idx", "test_score", "skill_match"):
            vals = batch[col].dropna()
            ref_std = float(service.scaler["std"][col])
            ref_mean = float(service.scaler["mean"][col])
            shift = float((vals.mean() - ref_mean) / ref_std) if len(vals) else 0.0
            drift[col] = {"mean_shift_in_train_std": shift,
                          "alert": abs(shift) >= service.serving["mean_shift_threshold_std"]}
            if drift[col]["alert"]:
                alerts.append(f"mean_shift:{col}")
        ref_missing = float(1 - pd.read_csv("data/processed/train.csv")["has_test"].mean())
        missing_rate = float(1 - batch["has_test"].mean())
        missing_alert = abs(missing_rate - ref_missing) >= service.serving["missing_rate_delta_threshold"]
        if missing_alert:
            alerts.append("missing_test_rate")
        positive_rate = float(batch["prediction_positive"].mean())
        pred_alert = abs(positive_rate - service.train_positive_rate) >= service.serving["positive_rate_delta_threshold"]
        if pred_alert:
            alerts.append("predicted_positive_rate")
    else:
        missing_rate, positive_rate, missing_alert, pred_alert = None, None, False, False
    return {"status": "alert" if alerts else ("ok" if n >= min_n else "insufficient_data"),
            "samples": n, "minimum_samples": min_n, "alerts": alerts,
            "structured_mean_shift": drift,
            "missing_test_rate": missing_rate,
            "missing_test_alert": missing_alert,
            "predicted_positive_rate": positive_rate,
            "train_positive_rate_reference": service.train_positive_rate,
            "positive_rate_alert": pred_alert,
            "text_present_rate": float(batch["text_present"].mean()),
            "privacy": "Texte brut non stocké; statistiques agrégées en mémoire, perdues au redémarrage."}
