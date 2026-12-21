"""Optimisation des hyperparamètres par Optuna (TPE + MedianPruner) et suivi MLflow."""
import argparse
import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.data.dataset import _build_struct_matrix, _compute_stats
from src.evaluation.rigorous import DEFAULT_MODELS, run_rigorous_evaluation
from src.train import train_seed
from src.tracking import get_author, get_dvc_lock_hash, get_git_hash, log_model_params_and_tags, mlflow_run
from src.utils import get_logger, load_params, paths

OPTUNA_SEEDS = (0, 1)
OPTIMIZE_MODELS = DEFAULT_MODELS + ["logreg_struct"]
MODEL_SPECS = {
    "unimodal_text": (["text"], None),
    "unimodal_struct": (["struct"], None),
    "fusion_concat": (["text", "struct"], "concat"),
    "fusion_late": (["text", "struct"], "late"),
    "fusion_gmu": (["text", "struct"], "gmu"),
}


def parse_args(argv=None):
    """Analyse les arguments CLI pour l'optimisation Optuna."""
    parser = argparse.ArgumentParser(description="Optimisation Optuna des 5 modèles (projet6)")
    parser.add_argument("--model-config", default="configs/model.yaml", help="Config de base")
    parser.add_argument(
        "--models",
        default=",".join(OPTIMIZE_MODELS),
        help="Modèles à optimiser (séparés par des virgules)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Budget cible d'essais Optuna par modèle (défaut : 30)",
    )
    parser.add_argument(
        "--storage",
        default="sqlite:///optuna.db",
        help="URL de stockage Optuna (défaut : sqlite:///optuna.db)",
    )
    parser.add_argument("--ckpts-dir", default="optuna_ckpts", help="Dossier des checkpoints d'essais")
    parser.add_argument("--best-dir", default="configs/best", help="Dossier d'export des configs YAML")
    parser.add_argument("--plots-dir", default="reports/task5/B", help="Dossier des graphiques Optuna")
    parser.add_argument("--seed", type=int, default=None, help="Graine du TPESampler")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Supprime et recrée les études Optuna existantes avant de lancer",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Réentraîne les meilleures configs sur toutes les graines (0..9) après optimisation",
    )
    parser.add_argument(
        "--eval-rigorous",
        action="store_true",
        help="Relance l'évaluation rigoureuse après réentraînement",
    )
    return parser.parse_args(argv)


def _build_trial_config(base_cfg, model_name, trial):
    """Échantillonne les hyperparamètres Optuna et construit la config du modèle."""
    modalities, fusion_name = MODEL_SPECS[model_name]
    is_fusion = len(modalities) > 1

    cfg = copy.deepcopy(base_cfg)
    cfg["modalities"] = list(modalities)
    cfg["d"] = int(trial.suggest_categorical("d", [64, 128, 256]))

    enc_dropout = float(trial.suggest_float("encoder_dropout", 0.0, 0.5))
    head_dropout = float(trial.suggest_float("head_dropout", 0.0, 0.5))
    cfg["encoders"] = {
        "text": {"name": "mlp", "dropout": enc_dropout},
        "struct": {"name": "mlp", "dropout": enc_dropout},
    }
    cfg["fusion"] = {
        "name": fusion_name or base_cfg.get("fusion", {}).get("name", "gmu"),
        "dropout": head_dropout,
    }

    if is_fusion:
        cfg["modality_dropout"] = float(trial.suggest_float("modality_dropout", 0.0, 0.5))
        cfg["aux_loss_weight"] = float(trial.suggest_float("aux_loss_weight", 0.0, 0.5))
    else:
        cfg["modality_dropout"] = 0.0
        cfg["aux_loss_weight"] = 0.0

    lr = float(trial.suggest_float("lr", 1e-5, 1e-2, log=True))
    # En unimodal, la tête réutilise lr_fusion = lr sans hyperparamètre séparé.
    lr_fusion = (
        float(trial.suggest_float("lr_fusion", 1e-5, 1e-2, log=True)) if is_fusion else lr
    )

    cfg["train"]["lr"] = lr
    cfg["train"]["lr_fusion"] = lr_fusion
    cfg["train"]["batch_size"] = int(trial.suggest_categorical("batch_size", [16, 32, 64]))
    cfg["train"]["weight_decay"] = float(trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True))
    return cfg


def _config_from_best_params(base_cfg, model_name, best_params):
    """Reconstruit la configuration YAML complète à partir de best_trial.params."""
    modalities, fusion_name = MODEL_SPECS[model_name]
    is_fusion = len(modalities) > 1

    cfg = copy.deepcopy(base_cfg)
    cfg["modalities"] = list(modalities)
    cfg["d"] = int(best_params["d"])

    enc_dropout = float(best_params["encoder_dropout"])
    head_dropout = float(best_params["head_dropout"])
    cfg["encoders"] = {
        "text": {"name": "mlp", "dropout": enc_dropout},
        "struct": {"name": "mlp", "dropout": enc_dropout},
    }
    cfg["fusion"] = {
        "name": fusion_name or base_cfg.get("fusion", {}).get("name", "gmu"),
        "dropout": head_dropout,
    }

    if is_fusion:
        cfg["modality_dropout"] = float(best_params["modality_dropout"])
        cfg["aux_loss_weight"] = float(best_params["aux_loss_weight"])
    else:
        cfg["modality_dropout"] = 0.0
        cfg["aux_loss_weight"] = 0.0

    lr = float(best_params["lr"])
    cfg["train"]["lr"] = lr
    cfg["train"]["lr_fusion"] = float(best_params["lr_fusion"]) if is_fusion else lr
    cfg["train"]["batch_size"] = int(best_params["batch_size"])
    cfg["train"]["weight_decay"] = float(best_params["weight_decay"])
    return cfg


def _save_optuna_figure(ax_or_axes, out_path):
    """Sauvegarde une figure Optuna (Axes unique ou tableau d'Axes) puis ferme la figure."""
    arr = np.atleast_1d(ax_or_axes).ravel()
    fig = arr[0].figure
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _export_study_plots(study, model_name, plots_dir):
    """Génère historique, importance des hyperparamètres et slice plots dans reports/task5/B/."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not completed:
        return

    _save_optuna_figure(plot_optimization_history(study), plots_dir / f"{model_name}_history.png")
    _save_optuna_figure(plot_slice(study), plots_dir / f"{model_name}_slice.png")

    if len(completed) >= 2:
        try:
            _save_optuna_figure(
                plot_param_importances(study), plots_dir / f"{model_name}_importance.png"
            )
        except (ValueError, RuntimeError):
            # Peut arriver si tous les essais ont exactement la même valeur objective.
            pass


def optimize_logreg_struct(
    params,
    n_trials=30,
    storage="sqlite:///optuna.db",
    best_dir="configs/best",
    plots_dir="reports/task5/B",
    seed=42,
    reset=False,
    log=None,
):
    """Optimise le paramètre C de la baseline logreg_struct sur la validation (jamais le test)."""
    model_name = "logreg_struct"
    study_name = f"projet6_{model_name}"
    if reset:
        try:
            optuna.delete_study(study_name=study_name, storage=storage)
        except KeyError:
            pass

    sampler = TPESampler(seed=int(seed))
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    finished = [t for t in study.trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)]
    remaining = max(0, int(n_trials) - len(finished))

    processed_dir = paths(params)["processed"]
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    x_train = _build_struct_matrix(train_df, params)
    x_val = _build_struct_matrix(val_df, params)
    mean, std = _compute_stats(x_train)
    x_train_std = (np.nan_to_num(x_train, nan=0.0) - mean) / std
    x_val_std = (np.nan_to_num(x_val, nan=0.0) - mean) / std
    y_train = train_df["label"].to_numpy(dtype=int)
    y_val = val_df["label"].to_numpy(dtype=int)

    def objective(trial):
        c_val = float(trial.suggest_float("C", 1e-4, 1e3, log=True))
        with mlflow_run(params, run_name=f"optuna_{model_name}_t{trial.number}"):
            mlflow.log_params({
                "model_name": model_name,
                "C": c_val,
                "max_iter": 1000,
                "optuna_trial": trial.number,
                "optuna_study": study_name,
                "optuna_budget": int(n_trials),
                "git_commit": get_git_hash(),
                "dvc_lock_hash": get_dvc_lock_hash(),
            })
            mlflow.set_tags({
                "model_type": "baseline-logreg-struct",
                "author": get_author(),
                "optuna_study": study_name,
                "trial_status": "complete",
            })
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=int(params["seed"]))
            clf.fit(x_train_std, y_train)
            val_prob = clf.predict_proba(x_val_std)[:, 1]
            val_auc = float(roc_auc_score(y_val, val_prob))
            mlflow.log_metric("val_auc", val_auc)
            return val_auc

    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    best_c = float(study.best_trial.params["C"])
    best_cfg = {
        "model": model_name,
        "C": best_c,
        "max_iter": 1000,
        "best_val_auc": float(study.best_value),
    }
    best_path = Path(best_dir) / f"{model_name}.yaml"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    with open(best_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(best_cfg, f, sort_keys=False, allow_unicode=True)

    _export_study_plots(study, model_name, Path(plots_dir))

    summary = {
        "model": model_name,
        "study_name": study_name,
        "n_trials_total": len(study.trials),
        "n_complete": sum(t.state == TrialState.COMPLETE for t in study.trials),
        "n_pruned": sum(t.state == TrialState.PRUNED for t in study.trials),
        "best_trial": int(study.best_trial.number),
        "best_val_auc": round(float(study.best_value), 6),
        "best_config_path": str(best_path),
        "best_params": study.best_trial.params,
    }
    if log is not None:
        log.info(json.dumps(summary, ensure_ascii=False))
    return summary


def optimize_model(
    model_name,
    base_cfg,
    params,
    model_config_path,
    n_trials=30,
    storage="sqlite:///optuna.db",
    ckpts_dir="optuna_ckpts",
    best_dir="configs/best",
    plots_dir="reports/task5/B",
    seed=42,
    reset=False,
    log=None,
):
    """Optimise un modèle avec Optuna (TPE + MedianPruner), persiste dans optuna.db et exporte."""
    if model_name == "logreg_struct":
        return optimize_logreg_struct(
            params=params,
            n_trials=n_trials,
            storage=storage,
            best_dir=best_dir,
            plots_dir=plots_dir,
            seed=seed,
            reset=reset,
            log=log,
        )
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Modèle inconnu '{model_name}' ; attendus : {list(MODEL_SPECS)}")

    study_name = f"projet6_{model_name}"
    if reset:
        try:
            optuna.delete_study(study_name=study_name, storage=storage)
        except KeyError:
            pass

    sampler = TPESampler(seed=int(seed))
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    finished = [t for t in study.trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)]
    remaining = max(0, int(n_trials) - len(finished))
    max_epochs = int(base_cfg["train"]["epochs"])
    ckpts_root = Path(ckpts_dir)

    def objective(trial):
        trial_cfg = _build_trial_config(base_cfg, model_name, trial)
        trial_ckpts = ckpts_root / f"trial_{trial.number}"
        seed_aucs = []

        with mlflow_run(params, run_name=f"optuna_{model_name}_t{trial.number}"):
            log_model_params_and_tags(
                trial_cfg,
                extra_params={
                    "model_name": model_name,
                    "optuna_trial": trial.number,
                    "optuna_study": study_name,
                    "optuna_budget": int(n_trials),
                },
            )
            mlflow.set_tag("optuna_study", study_name)

            try:
                for s_idx, tr_seed in enumerate(OPTUNA_SEEDS):

                    def on_epoch(epoch, val_auc, _val_loss, offset=s_idx * max_epochs):
                        step = offset + epoch
                        trial.report(val_auc, step=step)
                        if trial.should_prune():
                            raise optuna.TrialPruned(
                                f"Essai {trial.number} élagué à l'étape {step} (val_auc={val_auc:.4f})"
                            )

                    res = train_seed(
                        cfg=trial_cfg,
                        params=params,
                        model_config_path=model_config_path,
                        model_name=model_name,
                        seed=tr_seed,
                        smoke=False,
                        log=None,
                        models_dir=trial_ckpts,
                        epoch_callback=on_epoch,
                        log_mlflow=False,
                    )
                    seed_aucs.append(float(res["best_val_auc"]))
                    mlflow.log_metric(f"val_auc_seed{tr_seed}", float(res["best_val_auc"]))
            except optuna.TrialPruned:
                mlflow.set_tag("trial_status", "pruned")
                raise

            mean_val_auc = float(np.mean(seed_aucs))
            mlflow.set_tag("trial_status", "complete")
            mlflow.log_metric("mean_val_auc", mean_val_auc)
            return mean_val_auc

    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    best_cfg = _config_from_best_params(base_cfg, model_name, study.best_trial.params)
    best_path = Path(best_dir) / f"{model_name}.yaml"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    with open(best_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(best_cfg, f, sort_keys=False, allow_unicode=True)

    _export_study_plots(study, model_name, Path(plots_dir))

    summary = {
        "model": model_name,
        "study_name": study_name,
        "n_trials_total": len(study.trials),
        "n_complete": sum(t.state == TrialState.COMPLETE for t in study.trials),
        "n_pruned": sum(t.state == TrialState.PRUNED for t in study.trials),
        "best_trial": int(study.best_trial.number),
        "best_val_auc": round(float(study.best_value), 6),
        "best_config_path": str(best_path),
        "best_params": study.best_trial.params,
    }
    if log is not None:
        log.info(json.dumps(summary, ensure_ascii=False))
    return summary


def retrain_best_models(models, base_params, best_dir="configs/best", log=None):
    """Réentraîne chaque meilleure configuration YAML sur toutes les graines (0..9) dans models/."""
    results = {}
    for model_name in models:
        if model_name == "logreg_struct":
            # logreg_struct est déterministe et réajusté directement sur train dans rigorous.py.
            continue
        cfg_path = Path(best_dir) / f"{model_name}.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Configuration optimale introuvable : {cfg_path}")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        seeds = [int(s) for s in cfg["train"]["seeds"]]
        model_res = []
        for seed in seeds:
            model_res.append(
                train_seed(
                    cfg=cfg,
                    params=base_params,
                    model_config_path=str(cfg_path),
                    model_name=model_name,
                    seed=seed,
                    smoke=False,
                    log=log,
                )
            )
        results[model_name] = model_res
    return results


def main(argv=None):
    """Point d'entrée CLI pour l'optimisation Optuna et le réentraînement optionnel."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("optimize")
    seed = int(params["seed"] if args.seed is None else args.seed)

    with open(args.model_config, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for model_name in models:
        summaries.append(
            optimize_model(
                model_name=model_name,
                base_cfg=base_cfg,
                params=params,
                model_config_path=args.model_config,
                n_trials=args.n_trials,
                storage=args.storage,
                ckpts_dir=args.ckpts_dir,
                best_dir=args.best_dir,
                plots_dir=plots_dir,
                seed=seed,
                reset=args.reset,
                log=log,
            )
        )

    with open(plots_dir / "optimization_summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    pd.DataFrame(
        [
            {
                "Modèle": s["model"],
                "Essais totaux": s["n_trials_total"],
                "Complétés": s["n_complete"],
                "Élagués": s["n_pruned"],
                "Meilleur essai": s["best_trial"],
                "Meilleure AUC val (graines 0-1)": s["best_val_auc"],
                "Config": s["best_config_path"],
            }
            for s in summaries
        ]
    ).to_csv(plots_dir / "optimization_summary.csv", index=False, encoding="utf-8-sig")

    if args.retrain:
        retrain_best_models(models, params, best_dir=args.best_dir, log=log)
        if args.eval_rigorous:
            neural_models = [m for m in models if m != "logreg_struct"]
            run_rigorous_evaluation(
                params=params,
                models_root=paths(params).get("models", Path("models")),
                model_names=neural_models or None,
                logreg_config_path=Path(args.best_dir) / "logreg_struct.yaml",
                log=log,
            )
    return summaries


if __name__ == "__main__":
    main()
