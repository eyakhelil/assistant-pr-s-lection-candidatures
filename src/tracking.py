"""Utilitaires de traçabilité (Git, DVC, MLflow) pour l'entraînement et l'évaluation."""
import hashlib
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import mlflow


def get_git_hash(short=False):
    """Retourne le hash du commit Git courant (ou 'unknown' si indisponible)."""
    cmd = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return res.stdout.strip() or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def get_dvc_lock_hash(lock_path="dvc.lock"):
    """Calcule le hash SHA256 de dvc.lock s'il existe, sinon retourne 'none'."""
    p = Path(lock_path)
    if not p.exists():
        return "none"
    return hashlib.sha256(p.read_bytes()).hexdigest()


def flatten_dict(d, prefix=""):
    """Aplatit un dictionnaire imbriqué pour l'enregistrement dans MLflow."""
    flat = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(flatten_dict(v, prefix=key))
        elif isinstance(v, (list, tuple)):
            flat[key] = ",".join(str(x) for x in v)
        else:
            flat[key] = v
    return flat


def infer_model_type(cfg):
    """Déduit le tag model_type depuis la configuration du modèle."""
    modalities = list(cfg.get("modalities", []))
    if modalities == ["text"]:
        return "unimodal-text"
    if modalities == ["struct"]:
        return "unimodal-struct"
    fusion_name = cfg.get("fusion", {}).get("name", "gmu")
    if fusion_name == "gmu":
        return "fusion-retenue"
    return "fusion-simple"


def get_author():
    """Retourne l'auteur courant via MLFLOW_AUTHOR, git config ou 'projet6'."""
    if os.environ.get("MLFLOW_AUTHOR"):
        return os.environ["MLFLOW_AUTHOR"]
    try:
        res = subprocess.run(
            ["git", "config", "user.name"], capture_output=True, text=True, check=True
        )
        name = res.stdout.strip()
        if name:
            return name
    except (subprocess.SubprocessError, OSError):
        pass
    return "projet6"


def setup_mlflow(params):
    """Configure l'URI de suivi et l'expérience MLflow à partir de params.yaml."""
    ml_cfg = params["mlflow"]
    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    mlflow.set_experiment(ml_cfg["experiment"])


@contextmanager
def mlflow_run(params, run_name, tags=None, nested=False):
    """Contexte MLflow initialisant l'expérience depuis params.yaml."""
    setup_mlflow(params)
    with mlflow.start_run(run_name=run_name, tags=tags, nested=nested) as run:
        yield run


def log_model_params_and_tags(cfg, seed=None, extra_params=None):
    """Enregistre les paramètres aplatis, empreintes Git/DVC et tags standards dans le run actif."""
    flat = flatten_dict(cfg)
    flat["git_commit"] = get_git_hash()
    flat["dvc_lock_hash"] = get_dvc_lock_hash()
    if seed is not None:
        flat["seed"] = int(seed)
    if extra_params:
        flat.update(extra_params)

    # MLflow limite la longueur des valeurs de paramètres à 500 caractères.
    safe_params = {k: str(v)[:500] for k, v in flat.items()}
    mlflow.log_params(safe_params)
    mlflow.set_tags({"model_type": infer_model_type(cfg), "author": get_author()})
