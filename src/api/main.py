"""API d'inférence du prototype Tâche 6 (GMU multimodale, monitoring dérive & Prometheus)."""
from collections import deque
from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
from typing import Literal

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import PlainTextResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.preprocessing.inference_prep import encode_inference_inputs
from src.utils import load_params

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


def settings():
    p = load_params()
    serving = yaml.safe_load(open("configs/serving.yaml", encoding="utf-8"))
    return p, serving


def _resolve_mlflow_path(uri: str) -> str:
    """Resolve Windows file:.../mlruns/... URIs inside the Docker container (/app/mlruns)."""
    normalized = uri.replace("\\", "/")
    if "/mlruns/" in normalized:
        relative = normalized.split("/mlruns/", 1)[1]
        container_path = Path("/app/mlruns") / relative
        if container_path.exists():
            return str(container_path)
    return uri


def _rbf_mmd2(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased RBF-kernel MMD^2 between standardized embedding batches x and y."""
    if len(x) < 2 or len(y) < 2:
        return 0.0
    gamma = 1.0 / max(1, x.shape[1])
    xx = np.exp(-gamma * np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1))
    yy = np.exp(-gamma * np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1))
    xy = np.exp(-gamma * np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1))
    n, m = len(x), len(y)
    sum_xx = (xx.sum() - np.trace(xx)) / (n * (n - 1))
    sum_yy = (yy.sum() - np.trace(yy)) / (m * (m - 1))
    return float(max(0.0, sum_xx + sum_yy - 2.0 * xy.mean()))


def _process_rss_bytes() -> int:
    statm = Path("/proc/self/statm")
    if statm.exists():
        pages = int(statm.read_text(encoding="utf-8").split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    return 0


class StructuredInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    years_experience: float = Field(ge=0, le=50)
    degree_level: Literal["none", "bachelor", "master", "phd"]
    test_score: float | None = Field(default=None, ge=0, le=100)
    skill_match: int = Field(ge=0, le=8)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str | None = None
    structured: StructuredInput | None = None

    @model_validator(mode="after")
    def require_at_least_one_modality(self):
        has_text = self.text is not None and bool(self.text.strip())
        if not has_text and self.structured is None:
            raise ValueError("Au moins une modalité (text ou structured) est requise.")
        return self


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
        client = MlflowClient()
        load_uri = model_uri
        run_id = None
        if "@" in model_uri:
            registered = client.get_model_version_by_alias(model_name, alias)
            self.version = str(registered.version)
            run_id = registered.run_id
            load_uri = _resolve_mlflow_path(registered.source)
        elif model_uri.startswith("models:/"):
            version_str = model_uri.rsplit("/", 1)[-1]
            registered = client.get_model_version(model_name, version_str)
            self.version = str(registered.version)
            run_id = registered.run_id
            load_uri = _resolve_mlflow_path(registered.source)
        else:
            self.version = model_uri.rsplit("/", 1)[-1]
            if model_uri.startswith("runs:/"):
                run_id = model_uri.split("/")[1]

        self.model = mlflow.pytorch.load_model(load_uri, map_location="cpu")
        self.model.eval()
        self.model_name = model_name
        self.model_uri = model_uri

        if run_id is None:
            raise RuntimeError("Impossible de déterminer le run_id MLflow pour charger le prétraitement.")
        run_info = client.get_run(run_id).info
        local_prep = Path(_resolve_mlflow_path(run_info.artifact_uri)) / "preprocess" / "preprocess.joblib"
        if local_prep.exists():
            prep_path = str(local_prep)
        else:
            prep_path = client.download_artifacts(run_id, "preprocess/preprocess.joblib")
        bundle = joblib.load(prep_path)
        self.text_pipeline = bundle["text_pipeline"]
        self.scaler = bundle["scaler"]
        self.train_positive_rate = float(bundle["train_positive_rate"])
        self.train_missing_test_rate = float(bundle["train_missing_test_rate"])
        self.train_emb_sample = bundle.get("train_emb_sample")

        self.request_count = 0
        self.error_count = 0
        self.latency_sum_seconds = 0.0
        self.latency_buckets = {b: 0 for b in LATENCY_BUCKETS}
        self.monitor_rows = deque(maxlen=int(self.serving["monitor_window"]))
        self.monitor_embs = deque(maxlen=int(self.serving["monitor_window"]))

    def predict(self, payload: PredictRequest):
        started = time.perf_counter()
        text_present = payload.text is not None and bool(payload.text.strip())
        struct_present = payload.structured is not None
        structured_dict = payload.structured.model_dump() if struct_present else None
        inputs, mask = encode_inference_inputs(
            payload.text if text_present else None,
            structured_dict,
            self.text_pipeline,
            self.scaler,
            self.p,
        )
        with torch.inference_mode():
            output = self.model(inputs, mask)
            probability = float(torch.sigmoid(output["logit"]).item())

        if text_present:
            self.monitor_embs.append(inputs["text"].squeeze(0).numpy())
        self.monitor_rows.append({
            "years_experience": float(payload.structured.years_experience) if struct_present else None,
            "degree_idx": (float(self.p["structured"]["degrees"].index(payload.structured.degree_level))
                           if struct_present else None),
            "test_score": payload.structured.test_score if struct_present else None,
            "skill_match": float(payload.structured.skill_match) if struct_present else None,
            "has_test": int(payload.structured.test_score is not None) if struct_present else None,
            "prediction_positive": int(probability >= 0.5),
            "confidence": max(probability, 1 - probability),
            "text_present": int(text_present),
            "structured_present": int(struct_present),
        })
        latency_sec = time.perf_counter() - started
        latency_ms = latency_sec * 1000
        self.request_count += 1
        self.latency_sum_seconds += latency_sec
        for b in LATENCY_BUCKETS:
            if latency_sec <= b:
                self.latency_buckets[b] += 1

        modalities_used = [m for m, ok in (("text", text_present), ("structured", struct_present)) if ok]
        missing_modalities = [m for m, ok in (("text", text_present), ("structured", struct_present)) if not ok]
        return PredictResponse(
            prediction="class_1" if probability >= 0.5 else "class_0",
            confidence=max(probability, 1 - probability),
            modalities_used=modalities_used,
            modalities_ignored=[],
            missing_modalities=missing_modalities,
            model_version=self.version,
            latency_ms=latency_ms,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.inference = InferenceService()
    yield


app = FastAPI(title="Projet 6 — API multimodale", version="0.3.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    service = getattr(request.app.state, "inference", None)
    if service is not None:
        service.error_count += 1
    return await request_validation_exception_handler(request, exc)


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
    return {
        "model_name": service.model_name,
        "model_uri": service.model_uri,
        "model_version": service.version,
        "selected_model": metrics["selected_model"],
        "validation_auc": metrics["validation_auc_selected"],
        "test_auc_phase_d_mean": metrics["test_auc_phase_d_mean"],
        "model_card": "reports/task5_f/MODEL_CARD.md",
        "warning": "Prototype sur cible synthétique; usage de recrutement réel non validé.",
    }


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
        raise HTTPException(status_code=422, detail="Entrée invalide") from exc


@app.get("/metrics", response_class=None)
def metrics(request: Request):
    service = get_service(request)
    average = service.latency_sum_seconds / service.request_count if service.request_count else 0.0
    lines = [
        "# TYPE inference_requests_total counter",
        f"inference_requests_total {service.request_count}",
        "# TYPE inference_errors_total counter",
        f"inference_errors_total {service.error_count}",
        "# TYPE inference_latency_seconds histogram",
    ]
    for b in LATENCY_BUCKETS:
        lines.append(f'inference_latency_seconds_bucket{{le="{b}"}} {service.latency_buckets[b]}')
    lines.extend([
        f'inference_latency_seconds_bucket{{le="+Inf"}} {service.request_count}',
        f"inference_latency_seconds_sum {service.latency_sum_seconds:.9f}",
        f"inference_latency_seconds_count {service.request_count}",
        "# TYPE inference_latency_seconds_average gauge",
        f"inference_latency_seconds_average {average:.9f}",
        "# TYPE process_cpu_seconds_total counter",
        f"process_cpu_seconds_total {time.process_time():.6f}",
        "# TYPE process_resident_memory_bytes gauge",
        f"process_resident_memory_bytes {_process_rss_bytes()}",
    ])
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.get("/monitoring")
def monitoring(request: Request):
    """Aggregated drift snapshot (structured, text embeddings, predictions, missingness)."""
    service = get_service(request)
    rows = list(service.monitor_rows)
    n = len(rows)
    if n == 0:
        return {
            "status": "insufficient_data",
            "samples": 0,
            "minimum_samples": service.serving["monitor_min_samples"],
            "alerts": [],
            "privacy": "Texte brut non stocké; fenêtre numérique en mémoire uniquement.",
        }
    batch = pd.DataFrame(rows)
    alerts, drift = [], {}
    min_n = int(service.serving["monitor_min_samples"])
    text_drift = {"mean_shift_l2": None, "mmd_rbf": None, "alert": False}
    missing_text_rate = float(1 - batch["text_present"].mean())
    missing_struct_rate = float(1 - batch["structured_present"].mean())
    if n >= min_n:
        for col in ("years_experience", "degree_idx", "test_score", "skill_match"):
            vals = batch[col].dropna()
            ref_std = float(service.scaler["std"][col])
            ref_mean = float(service.scaler["mean"][col])
            shift = float((vals.mean() - ref_mean) / ref_std) if len(vals) else 0.0
            drift[col] = {
                "mean_shift_in_train_std": shift,
                "alert": abs(shift) >= service.serving["mean_shift_threshold_std"],
            }
            if drift[col]["alert"]:
                alerts.append(f"mean_shift:{col}")

        has_test_vals = batch["has_test"].dropna()
        missing_rate = float(1 - has_test_vals.mean()) if len(has_test_vals) else 0.0
        missing_alert = (abs(missing_rate - service.train_missing_test_rate)
                         >= service.serving["missing_rate_delta_threshold"])
        if missing_alert:
            alerts.append("missing_test_rate")

        mod_thresh = float(service.serving.get("missing_modality_threshold", 0.30))
        if missing_text_rate >= mod_thresh:
            alerts.append("missing_text_modality_rate")
        if missing_struct_rate >= mod_thresh:
            alerts.append("missing_structured_modality_rate")

        positive_rate = float(batch["prediction_positive"].mean())
        pred_alert = (abs(positive_rate - service.train_positive_rate)
                      >= service.serving["positive_rate_delta_threshold"])
        if pred_alert:
            alerts.append("predicted_positive_rate")

        embs = list(service.monitor_embs)
        if len(embs) >= 5:
            emb_arr = np.asarray(embs, dtype=np.float32)
            mean_shift_rms = float(np.sqrt(np.mean(emb_arr.mean(axis=0) ** 2)))
            mmd = (_rbf_mmd2(emb_arr, service.train_emb_sample)
                   if service.train_emb_sample is not None else 0.0)
            t_alert = (
                mean_shift_rms >= float(service.serving.get("text_shift_threshold", 0.35))
                or mmd >= float(service.serving.get("text_mmd_threshold", 0.04))
            )
            text_drift = {"mean_shift_rms": mean_shift_rms, "mmd_rbf": mmd, "alert": t_alert}
            if t_alert:
                alerts.append("text_embedding_drift")
    else:
        missing_rate, positive_rate, missing_alert, pred_alert = None, None, False, False
    return {
        "status": "alert" if alerts else ("ok" if n >= min_n else "insufficient_data"),
        "samples": n,
        "minimum_samples": min_n,
        "alerts": alerts,
        "structured_mean_shift": drift,
        "text_drift": text_drift,
        "missing_test_rate": missing_rate,
        "missing_test_alert": missing_alert,
        "missing_text_rate": missing_text_rate,
        "missing_structured_rate": missing_struct_rate,
        "predicted_positive_rate": positive_rate,
        "train_positive_rate_reference": service.train_positive_rate,
        "positive_rate_alert": pred_alert,
        "text_present_rate": float(batch["text_present"].mean()),
        "structured_present_rate": float(batch["structured_present"].mean()),
        "privacy": "Texte brut non stocké; statistiques agrégées en mémoire, perdues au redémarrage.",
    }
