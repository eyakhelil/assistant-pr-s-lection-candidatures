"""Reproducible bootstrap from a clean clone: build data, train GMU seed 0 if needed, register champion in MLflow."""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient

from src.data.dataset import fit_scaler
from src.engine import build_model, load_model_cfg, make_loader
from src.preprocessing.inference_prep import fit_text_pipeline
from src.train import train_one
from src.utils import get_logger, load_params, paths

DATA_STAGES = [
    "src.ingestion.generate_synthetic",
    "src.ingestion.ingest_resumes",
    "src.validation.validate_raw",
    "src.preprocessing.clean_text",
    "src.preprocessing.build_structured",
    "src.alignment.align",
    "src.preprocessing.split",
    "src.validation.validate_final",
    "src.fusion.embed",
]


def main():
    p = load_params()
    log = get_logger("bootstrap_champion")

    for mod in DATA_STAGES:
        log.info("Exécution étape données : %s", mod)
        subprocess.run([sys.executable, "-m", mod], check=True)

    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])

    ckpt_path = Path("models/task5_d/robust_gmu_seed0.pt")
    if not ckpt_path.exists():
        log.info("Checkpoint absent ; entraînement reproductible GMU (graine 0)...")
        cfg = load_model_cfg("gmu")
        train_one("gmu", 0, p, log, cfg_override=cfg, save_model=True,
                  checkpoint_prefix="task5_d/robust_gmu")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ds = make_loader("test", p, False).dataset
    model = build_model(ckpt["cfg"], ds)
    model.load_state_dict(ckpt["state"])
    model.eval()

    train_df = pd.read_csv(paths(p)["processed"] / "train.csv")
    scaler = fit_scaler(p)
    emb_train = np.load(paths(p)["processed"] / "emb_train.npy")
    emb_norm = ((emb_train - scaler["emb_mean"]) / scaler["emb_std"]).astype(np.float32)
    rng_ref = np.random.default_rng(p["seed"])
    ref_idx = rng_ref.choice(len(emb_norm), size=min(200, len(emb_norm)), replace=False)
    bundle = {
        "text_pipeline": fit_text_pipeline(p, train_df["text"].astype(str).tolist()),
        "scaler": scaler,
        "train_positive_rate": float(train_df["label"].mean()),
        "train_missing_test_rate": float(1.0 - train_df["has_test"].mean()),
        "train_emb_sample": emb_norm[ref_idx],
    }

    registered_name = "projet6-task5-final-gmu"
    with mlflow.start_run(run_name="bootstrap_champion_registration"):
        mlflow.set_tags({"phase": "bootstrap_champion", "model_name": "gmu"})
        with tempfile.TemporaryDirectory() as tmpdir:
            prep_path = Path(tmpdir) / "preprocess.joblib"
            joblib.dump(bundle, prep_path)
            mlflow.log_artifact(str(prep_path), artifact_path="preprocess")
        info = mlflow.pytorch.log_model(model, artifact_path="model", registered_model_name=registered_name)
        version = str(info.registered_model_version)
        MlflowClient().set_registered_model_alias(registered_name, "champion", version)
    print(f"Champion enregistré : {registered_name} v{version} (alias champion)")


if __name__ == "__main__":
    main()
