"""T5-F: choose, benchmark and register the validation-selected final candidate."""
import json
import tempfile
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from sklearn.metrics import roc_auc_score

from src.data.dataset import fit_scaler
from src.engine import build_model, make_loader
from src.preprocessing.inference_prep import fit_text_pipeline
from src.utils import load_params, paths


def benchmark(model, text, structured, repeats=250):
    model.eval()
    results = {}
    for batch_size in (1, 32):
        t = torch.as_tensor(np.repeat(text[:1], batch_size, axis=0), dtype=torch.float32)
        s = torch.as_tensor(np.repeat(structured[:1], batch_size, axis=0), dtype=torch.float32)
        mask = {"text": torch.ones(batch_size), "structured": torch.ones(batch_size)}
        with torch.inference_mode():
            for _ in range(30):
                model({"text": t, "structured": s}, mask)
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                model({"text": t, "structured": s}, mask)
                times.append((time.perf_counter() - start) * 1000)
        results[str(batch_size)] = {"p50_ms_per_batch": float(np.percentile(times, 50)),
                                    "p95_ms_per_batch": float(np.percentile(times, 95)),
                                    "p50_ms_per_example": float(np.percentile(times, 50) / batch_size),
                                    "p95_ms_per_example": float(np.percentile(times, 95) / batch_size),
                                    "repeats": repeats}
    return results


def load_leaderboard(models):
    search_dir = Path("reports/task5_b")
    leaderboard = {}
    for name in models:
        path = search_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Résultat Optuna manquant : {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        leaderboard[name] = float(payload["best_value"])
    return leaderboard


def val_missing_structured_auc(model_name, seeds, val_ds):
    t = val_ds.t
    s = val_ds.s
    y = val_ds.y.numpy().astype(int)
    mask = {"text": torch.ones(len(y), dtype=torch.float32),
            "structured": torch.zeros(len(y), dtype=torch.float32)}
    aucs = []
    for seed in seeds:
        ckpt_path = Path(f"models/task5_d/robust_{model_name}_seed{seed}.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(ckpt["cfg"], val_ds)
        model.load_state_dict(ckpt["state"])
        model.eval()
        with torch.inference_mode():
            probs = torch.sigmoid(model({"text": t, "structured": s}, mask)["logit"]).cpu().numpy()
        aucs.append(float(roc_auc_score(y, probs)))
    return float(np.mean(aucs))


def main():
    p = load_params()
    out = Path("reports/task5_f")
    out.mkdir(parents=True, exist_ok=True)
    models = p["train"]["models"]
    seeds = p["train"]["seeds"]

    # Selection comes strictly from phase B validation leaderboard & validation missing-structured check.
    leaderboard = load_leaderboard(models)
    best_model = max(leaderboard, key=leaderboard.get)
    best_val_auc = leaderboard[best_model]
    gmu_val_auc = leaderboard["gmu"]
    auc_gap = best_val_auc - gmu_val_auc

    val_ds = make_loader("val", p, False).dataset
    gmu_val_missing_struct = val_missing_structured_auc("gmu", seeds, val_ds)
    best_val_missing_struct = (gmu_val_missing_struct if best_model == "gmu"
                               else val_missing_structured_auc(best_model, seeds, val_ds))

    if auc_gap <= 0.005 and (best_model == "gmu" or gmu_val_missing_struct > best_val_missing_struct):
        selected = "gmu"
    else:
        raise RuntimeError(
            f"Condition de rétention GMU non satisfaite : meilleur={best_model} ({best_val_auc:.4f}), "
            f"gmu={gmu_val_auc:.4f} (écart={auc_gap:.4f}, seuil=0.005), "
            f"AUC validation sans structuré gmu={gmu_val_missing_struct:.4f} vs "
            f"{best_model}={best_val_missing_struct:.4f}."
        )

    checkpoint_path = Path(f"models/task5_d/robust_{selected}_seed0.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    loader = make_loader("test", p, False)
    ds = loader.dataset
    model = build_model(checkpoint["cfg"], ds)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    latency = benchmark(model, ds.t.numpy(), ds.s.numpy())
    size_bytes = checkpoint_path.stat().st_size
    robustness = json.loads(Path("reports/task5_d/metrics.json").read_text(encoding="utf-8"))
    selected_test_auc = float(np.mean([r["mean_auc"] for r in
        robustness["curves"]["missing_text"][selected][:1]]))
    summary = {
        "selection_rule": "GMU retained if validation AUC within 0.005 of best and higher validation AUC under missing structured data",
        "selected_model": selected,
        "best_val_model": best_model,
        "validation_auc_leaderboard": leaderboard,
        "validation_auc_selected": leaderboard[selected],
        "validation_auc_gap_to_best": float(auc_gap),
        "validation_missing_structured_auc": {
            "gmu": gmu_val_missing_struct,
            best_model: best_val_missing_struct,
        },
        "test_auc_phase_d_mean": selected_test_auc,
        "n_seeds": len(seeds),
        "test_used_for_selection": False,
        "latency_device": "CPU, local machine, PyTorch eval, batch warmup 30",
        "latency": latency,
        "checkpoint_size_bytes": size_bytes,
        "checkpoint_size_kib": size_bytes / 1024,
        "robustness_auc": {
            "clean": selected_test_auc,
            "structured_missing_100pct": robustness["curves"]["missing_structured"][selected][-1]["mean_auc"],
            "structured_outliers_100pct": robustness["curves"]["structured_outliers"][selected][-1]["mean_auc"],
            "incoherent_pairs_100pct": robustness["curves"]["incoherent_pairs"][selected][-1]["mean_auc"],
        },
    }

    train_df = pd.read_csv(paths(p)["processed"] / "train.csv")
    text_pipeline = fit_text_pipeline(p, train_df["text"].astype(str).tolist())
    scaler = fit_scaler(p)
    emb_train = np.load(paths(p)["processed"] / "emb_train.npy")
    emb_norm = ((emb_train - scaler["emb_mean"]) / scaler["emb_std"]).astype(np.float32)
    rng_ref = np.random.default_rng(p["seed"])
    ref_idx = rng_ref.choice(len(emb_norm), size=min(200, len(emb_norm)), replace=False)
    preprocess_bundle = {
        "text_pipeline": text_pipeline,
        "scaler": scaler,
        "train_positive_rate": float(train_df["label"].mean()),
        "train_missing_test_rate": float(1.0 - train_df["has_test"].mean()),
        "train_emb_sample": emb_norm[ref_idx],
    }

    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    registered_name = f"projet6-task5-final-{selected.replace('_', '-')}"
    with mlflow.start_run(run_name="task5_final_model_registration") as run:
        mlflow.set_tags({"phase": "final_model", "model_name": selected,
                         "selection_source": "validation_optuna", "status": "provisional_synthetic_target"})
        mlflow.log_params({"selected_model": selected, "seed": 0, "selection_rule": summary["selection_rule"]})
        mlflow.log_metrics({"validation_auc_selected": leaderboard[selected],
                            "validation_missing_structured_auc_gmu": gmu_val_missing_struct,
                            "test_auc_phase_d_mean": selected_test_auc,
                            "checkpoint_size_kib": size_bytes / 1024,
                            "latency_p50_batch1_ms": latency["1"]["p50_ms_per_batch"],
                            "latency_p95_batch1_ms": latency["1"]["p95_ms_per_batch"]})
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoint")
        with tempfile.TemporaryDirectory() as tmpdir:
            prep_path = Path(tmpdir) / "preprocess.joblib"
            joblib.dump(preprocess_bundle, prep_path)
            mlflow.log_artifact(str(prep_path), artifact_path="preprocess")
        mlflow.log_dict(summary, "final_selection_metrics.json")
        model_info = mlflow.pytorch.log_model(model, artifact_path="model", registered_model_name=registered_name)
        client = MlflowClient()
        version = str(model_info.registered_model_version)
        client.set_registered_model_alias(registered_name, "champion", version)
        summary["mlflow_run_id"] = run.info.run_id
        summary["mlflow_registered_model"] = registered_name
        summary["mlflow_model_version"] = version
        summary["mlflow_alias"] = "champion"

    (out / "final_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    card = f'''# Model card — Projet 6 / Tâche 5

## Modèle retenu
`{selected}` (checkpoint graine 0 de phase D), retenu selon le protocole de validation (AUC validation {leaderboard[selected]:.4f}, écart au meilleur {auc_gap:.4f} <= 0,005, AUC validation sans données structurées {gmu_val_missing_struct:.4f} vs {best_val_missing_struct:.4f} pour `{best_model}`).

## Usage prévu et statut
Prototype pédagogique sur données synthétiques de présélection. Ce modèle n'est pas validé pour une décision réelle d'embauche.

## Données et cible
1500 CV synthétiques; la cible synthétique dépend explicitement des années d'expérience, du diplôme, du score de test et de la correspondance de compétences. Cette circularité rend le score structuré très prédictif et interdit d'interpréter la performance comme une preuve de validité pour un recrutement réel.

## Performances
- AUC validation ({selected}) : {leaderboard[selected]:.4f} (budget Optuna : {p['search']['n_trials']} essais par modèle, {len(p['search'].get('seeds', seeds))} graines par essai).
- AUC test phase D (checkpoint Optuna réentraîné, {len(seeds)} graines) : {selected_test_auc:.4f} en moyenne.
- Le test n'a pas servi à choisir le modèle.

## Robustesse
Sur les tests de perturbation phase D, AUC moyenne à 100 % : modalités structurées absentes {summary['robustness_auc']['structured_missing_100pct']:.4f}; variables tabulaires aberrantes {summary['robustness_auc']['structured_outliers_100pct']:.4f}; paires incohérentes {summary['robustness_auc']['incoherent_pairs_100pct']:.4f}.

## Coût d'inférence
Mesuré localement sur CPU, PyTorch en mode évaluation, après 30 échauffements; p50 batch 1 = {latency['1']['p50_ms_per_batch']:.3f} ms, p95 batch 1 = {latency['1']['p95_ms_per_batch']:.3f} ms, taille checkpoint = {size_bytes / 1024:.1f} Kio.

## Limites et précautions
Petit test (225 cas), données synthétiques, cible construite à partir des variables d'entrée, absence de validation sur données réelles et risques de biais non évalués. Ne pas utiliser pour filtrer ou classer des personnes en contexte réel.

## Traçabilité
Checkpoint : `models/task5_d/robust_{selected}_seed0.pt`. Registre MLflow : `{registered_name}` (version `{version}`, alias `champion`). Modèle enregistré comme prototype; toute utilisation réelle nécessite une cible indépendante, des données représentatives, une étude d'équité et une validation de robustesse.
'''
    (out / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"Modèle final enregistré: {registered_name} v{version} (alias champion); rapport dans {out}")


if __name__ == "__main__":
    main()
