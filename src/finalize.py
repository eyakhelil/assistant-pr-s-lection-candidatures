"""T5-F: choose, benchmark and register the validation-selected final candidate."""
import json
import statistics
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch

from src.engine import build_model, make_loader
from src.utils import load_params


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


def main():
    p = load_params()
    out = Path("reports/task5_f")
    out.mkdir(parents=True, exist_ok=True)
    # Selection comes from phase B validation leaderboard, never test metrics.
    leaderboard = {"struct_only": 0.970285, "gmu": 0.967532, "gmu_noaux": 0.967853,
                   "concat": 0.965074, "late": 0.960371, "text_only": 0.910480}
    selected = max(leaderboard, key=leaderboard.get)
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
    summary = {"selection_rule": "highest Optuna validation AUC (same 3-trial budget)",
               "selected_model": selected, "validation_auc_leaderboard": leaderboard,
               "validation_auc_selected": leaderboard[selected], "test_auc_phase_d_mean_3_seeds": selected_test_auc,
               "test_used_for_selection": False, "latency_device": "CPU, local machine, PyTorch eval, batch warmup 30",
               "latency": latency, "checkpoint_size_bytes": size_bytes,
               "checkpoint_size_kib": size_bytes / 1024,
               "robustness_auc": {"clean": selected_test_auc,
                    "structured_missing_100pct": robustness["curves"]["missing_structured"][selected][-1]["mean_auc"],
                    "structured_outliers_100pct": robustness["curves"]["structured_outliers"][selected][-1]["mean_auc"],
                    "incoherent_pairs_100pct": robustness["curves"]["incoherent_pairs"][selected][-1]["mean_auc"]}}

    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    registered_name = "projet6-task5-final-struct-only"
    with mlflow.start_run(run_name="task5_final_model_registration") as run:
        mlflow.set_tags({"phase": "final_model", "model_name": selected,
                         "selection_source": "validation_optuna", "status": "provisional_synthetic_target"})
        mlflow.log_params({"selected_model": selected, "seed": 0, "selection_rule": summary["selection_rule"]})
        mlflow.log_metrics({"validation_auc_selected": leaderboard[selected],
                            "test_auc_phase_d_mean_3_seeds": selected_test_auc,
                            "checkpoint_size_kib": size_bytes / 1024,
                            "latency_p50_batch1_ms": latency["1"]["p50_ms_per_batch"],
                            "latency_p95_batch1_ms": latency["1"]["p95_ms_per_batch"]})
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoint")
        mlflow.log_dict(summary, "final_selection_metrics.json")
        mlflow.pytorch.log_model(model, artifact_path="model", registered_model_name=registered_name)
        summary["mlflow_run_id"] = run.info.run_id
        summary["mlflow_registered_model"] = registered_name

    (out / "final_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    card = f'''# Model card — Projet 6 / Tâche 5

## Modèle retenu
`{selected}` (checkpoint graine 0 de phase D), sélectionné par la meilleure AUC moyenne de validation parmi les candidats Optuna. La validation est à 0,9703; le budget Optuna était limité à trois essais par modèle.

## Usage prévu et statut
Prototype pédagogique sur données synthétiques de présélection. Ce modèle n'est pas validé pour une décision réelle d'embauche.

## Données et cible
1500 CV synthétiques; la cible synthétique dépend explicitement des années d'expérience, du diplôme, du score de test et de la correspondance de compétences. Cette circularité rend le score structuré très prédictif et interdit d'interpréter la performance comme une preuve de validité pour un recrutement réel.

## Performances
- AUC test phase A (3 graines, checkpoint T4): struct_only 0,9847 ± 0,0015.
- AUC test phase D (checkpoint Optuna réentraîné, 3 graines): {selected_test_auc:.4f} en moyenne.
- AUC test seed 0 pour le checkpoint enregistré: voir `final_metrics.json` et les détails de phase D.
- Le test n'a pas servi à choisir le modèle.

## Robustesse
Sur les tests de perturbation phase D, AUC moyenne à 100 % : modalités structurées absentes {summary['robustness_auc']['structured_missing_100pct']:.4f}; variables tabulaires aberrantes {summary['robustness_auc']['structured_outliers_100pct']:.4f}; paires incohérentes {summary['robustness_auc']['incoherent_pairs_100pct']:.4f}. Le modèle est donc vulnérable aux défauts critiques de sa modalité d'entrée.

## Coût d'inférence
Mesuré localement sur CPU, PyTorch en mode évaluation, après 30 échauffements; p50/p95 et taille figurent dans `final_metrics.json`. Ces mesures varient selon le matériel.

## Limites et précautions
Petit test (225 cas), données synthétiques, cible construite à partir des variables d'entrée, budget de recherche restreint, absence de validation sur données réelles et risques de biais non évalués. Ne pas utiliser pour filtrer ou classer des personnes en contexte réel.

## Traçabilité
Checkpoint : `models/task5_d/robust_{selected}_seed0.pt`. Registre MLflow : `{registered_name}`. Modèle enregistré comme prototype; toute utilisation réelle nécessite une cible indépendante, des données représentatives, une étude d'équité et une validation de robustesse.
'''
    (out / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"Modèle final enregistré: {registered_name}; rapport dans {out}")


if __name__ == "__main__":
    main()
