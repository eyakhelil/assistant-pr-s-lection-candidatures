"""Automated retraining loop: ingest new data, run dvc repro, compare champion vs challenger."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

from src.data.dataset import fit_scaler
from src.engine import build_model, load_model_cfg, make_loader
from src.preprocessing.inference_prep import encode_inference_inputs, fit_text_pipeline
from src.train import train_one
from src.utils import get_logger, load_params, paths


def compute_promotion_margin(metrics_path="reports/task5_a/metrics.json", model_name="gmu",
                             n_std=2.0, fallback_margin=0.0035):
    """Return minimum AUC gain justified by seed-to-seed standard deviation."""
    path = Path(metrics_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        std = data.get("models", {}).get(model_name, {}).get("auc", {}).get("std")
        if std is not None and float(std) > 0:
            return float(n_std * float(std))
    return float(fallback_margin)


def should_promote(champion_auc: float, challenger_auc: float, margin: float) -> bool:
    """Promote only if challenger beats champion by strictly more than the seed-noise margin."""
    return (challenger_auc - champion_auc) > margin


def eval_mlflow_model(model, text_pipeline, scaler, ref_df, p):
    probs = []
    model.eval()
    with torch.inference_mode():
        for _, row in ref_df.iterrows():
            structured = {
                "years_experience": float(row["years_experience"]),
                "degree_level": str(row["degree_level"]),
                "test_score": None if pd.isna(row["test_score"]) else float(row["test_score"]),
                "skill_match": int(row["skill_match"]),
            }
            inputs, mask = encode_inference_inputs(str(row["text"]), structured, text_pipeline, scaler, p)
            probs.append(float(torch.sigmoid(model(inputs, mask)["logit"]).item()))
    return float(roc_auc_score(ref_df["label"].to_numpy(dtype=int), np.asarray(probs)))


def load_champion(model_name, tracking_uri):
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    reg = client.get_model_version_by_alias(model_name, "champion")
    model = mlflow.pytorch.load_model(f"models:/{model_name}@champion", map_location="cpu")
    prep_path = client.download_artifacts(reg.run_id, "preprocess/preprocess.joblib")
    bundle = joblib.load(prep_path)
    return reg, model, bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-data", default=None, help="CSV optionnel de nouvelles données étiquetées")
    parser.add_argument("--reference-csv", default="data/processed/test.csv")
    parser.add_argument("--model-name", default="projet6-task5-final-gmu")
    parser.add_argument("--run-dvc-repro", action="store_true", help="Exécute dvc repro avant la comparaison")
    parser.add_argument("--promote", action="store_true", help="Promeut le challenger si son gain dépasse la marge")
    parser.add_argument("--margin", type=float, default=None,
                        help="Marge minimale d'AUC (défaut : 2 * écart-type inter-graines)")
    args = parser.parse_args()

    p = load_params()
    log = get_logger("retrain")
    ref_df = pd.read_csv(args.reference_csv)

    if args.new_data:
        new_df = pd.read_csv(args.new_data)
        raw_path = paths(p)["raw"] / "synthetic" / "synthetic_resumes.csv"
        existing = pd.read_csv(raw_path)
        combined = pd.concat([existing, new_df], ignore_index=True).drop_duplicates(subset=["candidate_id"])
        combined.to_csv(raw_path, index=False)
        log.info("Nouvelles données intégrées : %d -> %d lignes", len(existing), len(combined))

    if args.run_dvc_repro:
        log.info("Exécution de dvc repro...")
        subprocess.run(["dvc", "repro"], check=True)

    # Évaluer le champion actuel
    champ_reg, champ_model, champ_bundle = load_champion(args.model_name, p["mlflow"]["tracking_uri"])
    champ_auc = eval_mlflow_model(
        champ_model, champ_bundle["text_pipeline"], champ_bundle["scaler"], ref_df, p
    )

    # Entraîner un challenger sur les données actuelles (ou charger le checkpoint réentraîné)
    cfg = load_model_cfg("gmu")
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    train_one("gmu", 0, p, log, cfg_override=cfg, save_model=True,
              checkpoint_prefix="challenger_gmu", run_tags={"phase": "retrain_challenger"})
    ckpt = torch.load("models/challenger_gmu_seed0.pt", map_location="cpu", weights_only=False)
    ds = make_loader("test", p, False).dataset
    challenger_model = build_model(ckpt["cfg"], ds)
    challenger_model.load_state_dict(ckpt["state"])

    train_df = pd.read_csv(paths(p)["processed"] / "train.csv")
    challenger_pipe = fit_text_pipeline(p, train_df["text"].astype(str).tolist())
    challenger_scaler = fit_scaler(p)
    challenger_auc = eval_mlflow_model(challenger_model, challenger_pipe, challenger_scaler, ref_df, p)

    margin = args.margin if args.margin is not None else compute_promotion_margin()
    better = should_promote(champ_auc, challenger_auc, margin)
    promoted = False
    new_version = None
    if better and args.promote:
        emb_train = np.load(paths(p)["processed"] / "emb_train.npy")
        emb_norm = ((emb_train - challenger_scaler["emb_mean"]) / challenger_scaler["emb_std"]).astype(np.float32)
        bundle = {
            "text_pipeline": challenger_pipe,
            "scaler": challenger_scaler,
            "train_positive_rate": float(train_df["label"].mean()),
            "train_missing_test_rate": float(1.0 - train_df["has_test"].mean()),
            "train_emb_sample": emb_norm[:min(200, len(emb_norm))],
        }
        with mlflow.start_run(run_name="challenger_promotion"):
            with tempfile.TemporaryDirectory() as tmpdir:
                prep_path = Path(tmpdir) / "preprocess.joblib"
                joblib.dump(bundle, prep_path)
                mlflow.log_artifact(str(prep_path), artifact_path="preprocess")
            info = mlflow.pytorch.log_model(
                challenger_model, artifact_path="model", registered_model_name=args.model_name
            )
            new_version = str(info.registered_model_version)
            MlflowClient().set_registered_model_alias(args.model_name, "champion", new_version)
            promoted = True

    result = {
        "champion_version": str(champ_reg.version),
        "champion_auc": champ_auc,
        "challenger_auc": challenger_auc,
        "auc_gain": challenger_auc - champ_auc,
        "promotion_margin": margin,
        "challenger_is_better": better,
        "promoted": promoted,
        "new_champion_version": new_version,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
