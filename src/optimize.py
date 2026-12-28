"""Recherche T5-B équitable : Optuna TPE + pruning, validation uniquement."""
import copy
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import optuna
import yaml
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from src.train import train_one
from src.utils import get_logger, load_params, paths


def data_version_hash(p):
    proc = paths(p)["processed"]
    h = hashlib.sha256()
    for fname in ("train.csv", "val.csv", "emb_train.npy", "emb_val.npy"):
        fpath = proc / fname
        if fpath.exists():
            h.update(fname.encode("utf-8"))
            h.update(fpath.read_bytes())
    return h.hexdigest()[:10]


def main():
    p = load_params()
    search = p["search"]
    models = p["train"]["models"]
    seeds = search.get("seeds", p["train"]["seeds"])
    log = get_logger("optimize")
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    out = Path("reports/task5_b")
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    storage_path = Path(p["mlflow"]["tracking_uri"]) / "optuna_task5b.db"
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path.resolve().as_posix()}"
    data_hash = data_version_hash(p)
    log.info("Empreinte des données pour Optuna : %s", data_hash)
    rows = []

    for model_name in models:
        study_name = f"task5b_{model_name}_{data_hash}"
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=TPESampler(seed=search["sampler_seed"], n_startup_trials=search["tpe_startup_trials"]),
            pruner=MedianPruner(n_startup_trials=search["pruner_startup_trials"],
                                n_warmup_steps=search["pruner_warmup_epochs"],
                                interval_steps=search["pruner_interval_epochs"]),
        )
        # Resume is explicit and deterministic: add only the trials missing from the fixed budget.
        remaining = max(0, search["n_trials"] - len(study.trials))
        log.info("%s : %d essai(s) à lancer, budget total=%d", model_name, remaining, search["n_trials"])

        def objective(trial):
            cfg_override = {
                "d": trial.suggest_categorical("d", search["d_choices"]),
                "hidden": trial.suggest_categorical("hidden", search["hidden_choices"]),
                "dropout": trial.suggest_float("dropout", *search["dropout_range"]),
                "freeze_encoders": trial.suggest_categorical("freeze_encoders", [False, True]),
            }
            train_override = {
                "lr_encoder": trial.suggest_float("lr_encoder", *search["lr_encoder_range"], log=True),
                "lr_fusion": trial.suggest_float("lr_fusion", *search["lr_fusion_range"], log=True),
                "batch_size": trial.suggest_categorical("batch_size", search["batch_sizes"]),
            }
            if "text" in p_model["models"][model_name]["modalities"] and \
                    "structured" in p_model["models"][model_name]["modalities"]:
                cfg_override["modality_dropout"] = trial.suggest_float(
                    "modality_dropout", *search["modality_dropout_range"])
            if model_name == "gmu":
                cfg_override["aux_loss_weight"] = trial.suggest_float(
                    "aux_loss_weight", *search["aux_loss_range"])
            elif model_name == "gmu_noaux":
                cfg_override["aux_loss_weight"] = 0.0

            results = []
            with mlflow.start_run(run_name=f"opt_{model_name}_trial{trial.number}"):
                mlflow.set_tags({"phase": "optuna", "model_name": model_name,
                                 "optuna_study": study_name, "trial_number": str(trial.number),
                                 "selection_split": "validation"})
                trial.set_user_attr("mlflow_run_id", mlflow.active_run().info.run_id)
                mlflow.log_params({"search.n_trials_per_model": search["n_trials"],
                                   "search.seeds_per_trial": len(seeds),
                                   **{f"trial.{k}": v for k, v in trial.params.items()}})
                for seed_i, seed in enumerate(seeds):
                    p_trial = copy.deepcopy(p)
                    p_trial["train"].update(train_override)

                    def report(epoch, value):
                        # Prune from the first fixed seed's validation curve; final objective
                        # remains the mean best validation AUC across every configured seed.
                        if seed_i == 0:
                            trial.report(value, step=epoch)
                            if trial.should_prune():
                                raise optuna.TrialPruned(f"élagué à l'époque {epoch}")

                    best = train_one(model_name, seed, p_trial, log,
                                     cfg_override=cfg_override, train_override=train_override,
                                     epoch_callback=report, save_model=False)
                    results.append(best)
                value = sum(results) / len(results)
                mlflow.log_metric("mean_best_val_auc", value)
                mlflow.log_metrics({f"best_val_auc_seed_{seed}": score
                                    for seed, score in zip(seeds, results)})
                trial.set_user_attr("per_seed_best_val_auc", results)
                trial.report(value, step=p["train"]["epochs"] + 1)
                return value

        p_model = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
        def mark_pruned_run(study_obj, finished_trial):
            if finished_trial.state == optuna.trial.TrialState.PRUNED:
                run_id = finished_trial.user_attrs.get("mlflow_run_id")
                if run_id:
                    mlflow.tracking.MlflowClient().set_terminated(run_id, status="KILLED")

        study.optimize(objective, n_trials=remaining, gc_after_trial=True,
                       show_progress_bar=False, callbacks=[mark_pruned_run])
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not complete:
            raise RuntimeError(f"Aucun essai complet pour {model_name}")
        try:
            importance = optuna.importance.get_param_importances(study)
        except (ValueError, RuntimeError):
            importance = {}
        payload = {
            "model": model_name,
            "objective": "mean best validation ROC-AUC across configured seeds",
            "budget_trials_per_model": search["n_trials"],
            "seeds_per_trial": seeds,
            "n_trials_complete": len(complete),
            "n_trials_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            "best_value": float(study.best_value),
            "best_params": study.best_params,
            "best_per_seed_validation_auc": study.best_trial.user_attrs.get("per_seed_best_val_auc", []),
            "importance": importance,
            "trials": [{"number": t.number, "state": t.state.name,
                        "value": float(t.value) if t.value is not None else None,
                        "params": t.params, "intermediate_values": t.intermediate_values}
                       for t in study.trials],
        }
        (out / f"{model_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for t in study.trials:
            rows.append({"model": model_name, "trial": t.number, "state": t.state.name,
                         "value": t.value, "params": json.dumps(t.params, sort_keys=True)})

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        done = [t for t in study.trials if t.value is not None]
        axes[0].plot([t.number for t in done], [t.value for t in done], "o-", label="AUC validation")
        axes[0].plot([max(t.number for t in done[:i + 1]) for i in range(len(done))],
                     [max(t.value for t in done[:i + 1]) for i in range(len(done))], "--", label="meilleur jusque-là")
        axes[0].set(xlabel="Essai Optuna", ylabel="AUC validation", title=f"Historique — {model_name}")
        axes[0].legend(fontsize=8)
        if importance:
            keys = list(importance)
            axes[1].barh(keys[::-1], [importance[k] for k in keys[::-1]])
        axes[1].set(title="Importance Optuna", xlabel="Importance")
        fig.tight_layout()
        fig.savefig(plots / f"{model_name}.png", dpi=150)
        plt.close(fig)
        log.info("%s meilleur AUC validation=%.4f; essais complets=%d; élagués=%d",
                 model_name, study.best_value, len(complete), payload["n_trials_pruned"])

    with (out / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "trial", "state", "value", "params"])
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"method": "Optuna TPE with MedianPruner", "budget_trials_per_model": search["n_trials"],
                "data_version": data_hash,
                "models": models, "seeds_per_trial": seeds, "training_split": "train",
                "selection_split": "validation", "test_used_for_optimization": False,
                "fair_budget": "same number of trials and seeds per model"}
    (out / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report = ["# Tâche 5 — Phase B : optimisation", "",
              f"Optuna TPE + MedianPruner; budget identique de {search['n_trials']} essais par modèle, "
              f"{len(seeds)} graines par essai. Objectif : moyenne de la meilleure AUC validation par graine. "
              "Le test n'est jamais chargé. Chaque essai et chaque entraînement par graine sont tracés dans MLflow.", "",
              "| Modèle | Meilleure AUC validation | Essais complets | Élagués | Paramètres retenus |",
              "|---|---:|---:|---:|---|"]
    for model_name in models:
        result = json.loads((out / f"{model_name}.json").read_text(encoding="utf-8"))
        selected = ", ".join(f"{k}={v}" for k, v in result["best_params"].items())
        report.append(f"| {model_name} | {result['best_value']:.4f} | {result['n_trials_complete']} | "
                      f"{result['n_trials_pruned']} | {selected} |")
    report += ["", f"Budget uniforme de {search['n_trials']} essais par modèle et {len(seeds)} graines; "
               "les valeurs servent à sélectionner des candidats sur validation, pas à conclure à une supériorité statistique.", "",
               "Les historiques, importances et détails complets sont dans les fichiers JSON, CSV et PNG voisins."]
    (out / "summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
