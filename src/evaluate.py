"""Évaluation finale unique sur le split test, matrices de confusion, agrégation et MLflow."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from src.data.dataset import get_dataloaders
from src.models import build_model
from src.tracking import get_dvc_lock_hash, get_git_hash, log_model_params_and_tags, mlflow_run
from src.utils import get_logger, load_params, paths


def parse_args(argv=None):
    """Analyse les arguments CLI de l'évaluation."""
    parser = argparse.ArgumentParser(description="Évaluation finale sur le split test (projet6)")
    parser.add_argument("--models-dir", default=None, help="Répertoire racine des checkpoints")
    parser.add_argument(
        "--models",
        default=None,
        help="Liste optionnelle de noms de modèles séparés par des virgules",
    )
    return parser.parse_args(argv)


def _safe_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


@torch.no_grad()
def _predict_test(model, loader, device, mask_modality=None):
    """Exécute une passe d'inférence complète sur le DataLoader test."""
    model.eval()
    probs = []
    targets = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
        mask = {k: v.to(device) for k, v in batch["mask"].items()}
        if mask_modality is not None and mask_modality in inputs:
            inputs[mask_modality] = torch.zeros_like(inputs[mask_modality])
            mask[mask_modality] = torch.zeros_like(mask[mask_modality])
        out = model(inputs, mask)
        probs.append(torch.sigmoid(out["logit"]).cpu().numpy())
        targets.append(batch["y"].numpy())
    return np.concatenate(targets), np.concatenate(probs)


def _save_confusion_matrix(cm, out_path, title):
    """Enregistre la matrice de confusion en image PNG."""
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["0", "1"],
        yticklabels=["0", "1"],
        xlabel="Prédit",
        ylabel="Réel",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    ddof = 1 if len(arr) > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def _fmt(mean_val, std_val):
    return f"{mean_val:.3f} ± {std_val:.3f}"


def _discover_checkpoints(models_root, filter_names=None):
    """Découvre les checkpoints groupés par nom de modèle dans models_root."""
    if not models_root.exists():
        raise FileNotFoundError(f"Répertoire de modèles introuvable : {models_root}")

    grouped = {}
    for sub in sorted(p for p in models_root.iterdir() if p.is_dir()):
        if filter_names is not None and sub.name not in filter_names:
            continue
        ckpts = sorted(sub.glob("seed_*.pt"))
        if ckpts:
            grouped[sub.name] = ckpts
    if not grouped:
        raise FileNotFoundError(f"Aucun checkpoint seed_*.pt trouvé dans {models_root}")
    return grouped


def evaluate_all(params, models_root, filter_names=None, log=None):
    """Évalue tous les modèles/graines une seule fois sur test, agrège et logge MLflow."""
    reports_dir = paths(params)["reports"]
    plots_dir = reports_dir / "plots"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    threshold = float(params["target"]["threshold"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grouped = _discover_checkpoints(models_root, filter_names=filter_names)

    summary_metrics = {}
    table_rows = []

    with mlflow_run(params, run_name="evaluation"):
        mlflow.log_params({"git_commit": get_git_hash(), "dvc_lock_hash": get_dvc_lock_hash()})

        for model_name, ckpt_paths in grouped.items():
            per_seed = []
            sample_cfg = None
            n_params = 0

            for ckpt_path in ckpt_paths:
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                cfg = ckpt["model_cfg"]
                sample_cfg = cfg
                n_params = int(ckpt["n_params"])
                seed = int(ckpt["seed"])
                batch_size = int(cfg["train"]["batch_size"])

                test_loader = get_dataloaders(
                    params,
                    batch_size=batch_size,
                    seed=seed,
                    splits=("test",),
                    stats=ckpt.get("stats"),
                )["test"]

                model = build_model(cfg, d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
                model.load_state_dict(ckpt["model_state_dict"])
                model.to(device)

                # Évaluation unique sur le split test pour cette graine.
                y_true, y_prob = _predict_test(model, test_loader, device)
                y_pred = (y_prob >= threshold).astype(int)
                auc = _safe_auc(y_true, y_prob)
                f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
                acc = float(accuracy_score(y_true, y_pred))

                cm = confusion_matrix(y_true.astype(int), y_pred, labels=[0, 1])
                cm_path = plots_dir / f"cm_{model_name}_seed{seed}.png"
                _save_confusion_matrix(cm, cm_path, f"{model_name} (seed={seed})")

                _, prob_no_text = _predict_test(model, test_loader, device, mask_modality="text")
                _, prob_no_struct = _predict_test(model, test_loader, device, mask_modality="struct")
                auc_no_text = _safe_auc(y_true, prob_no_text)
                auc_no_struct = _safe_auc(y_true, prob_no_struct)

                per_seed.append({
                    "seed": seed,
                    "auc": auc,
                    "f1_macro": f1_macro,
                    "accuracy": acc,
                    "auc_no_text": auc_no_text,
                    "auc_no_struct": auc_no_struct,
                    "mean_epoch_time": float(ckpt.get("mean_epoch_time", 0.0)),
                })

            auc_m, auc_s = _mean_std([r["auc"] for r in per_seed])
            f1_m, f1_s = _mean_std([r["f1_macro"] for r in per_seed])
            acc_m, acc_s = _mean_std([r["accuracy"] for r in per_seed])
            nt_m, nt_s = _mean_std([r["auc_no_text"] for r in per_seed])
            ns_m, ns_s = _mean_std([r["auc_no_struct"] for r in per_seed])
            tm_m, tm_s = _mean_std([r["mean_epoch_time"] for r in per_seed])
            modalities_str = ",".join(sample_cfg.get("modalities", []))

            summary_metrics[model_name] = {
                "modalities": modalities_str,
                "n_params": n_params,
                "auc_mean": round(auc_m, 4),
                "auc_std": round(auc_s, 4),
                "f1_macro_mean": round(f1_m, 4),
                "f1_macro_std": round(f1_s, 4),
                "accuracy_mean": round(acc_m, 4),
                "accuracy_std": round(acc_s, 4),
                "auc_no_text_mean": round(nt_m, 4),
                "auc_no_text_std": round(nt_s, 4),
                "auc_no_struct_mean": round(ns_m, 4),
                "auc_no_struct_std": round(ns_s, 4),
                "mean_epoch_time_mean": round(tm_m, 4),
                "mean_epoch_time_std": round(tm_s, 4),
                "per_seed": per_seed,
            }

            table_rows.append({
                "Modèle": model_name,
                "Modalités": modalities_str,
                "AUC": _fmt(auc_m, auc_s),
                "F1 macro": _fmt(f1_m, f1_s),
                "Nb paramètres": n_params,
                "Temps/époque": f"{tm_m:.3f}s",
                "AUC text masqué": _fmt(nt_m, nt_s),
                "AUC struct masqué": _fmt(ns_m, ns_s),
            })

            with mlflow_run(params, run_name=f"eval_{model_name}", nested=True):
                log_model_params_and_tags(sample_cfg, extra_params={"model_name": model_name})
                mlflow.log_metrics({
                    "test_auc_mean": auc_m,
                    "test_auc_std": auc_s,
                    "test_f1_macro_mean": f1_m,
                    "test_accuracy_mean": acc_m,
                    "test_auc_no_text_mean": nt_m,
                    "test_auc_no_struct_mean": ns_m,
                    "n_params": n_params,
                })

            if log is not None:
                log.info(
                    json.dumps({
                        "model": model_name,
                        "test_auc": _fmt(auc_m, auc_s),
                        "f1_macro": _fmt(f1_m, f1_s),
                        "auc_no_text": _fmt(nt_m, nt_s),
                        "auc_no_struct": _fmt(ns_m, ns_s),
                    })
                )

        metrics_path = reports_dir / "metrics.json"
        table_path = reports_dir / "results_table.csv"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(summary_metrics, f, indent=2)
        pd.DataFrame(table_rows).to_csv(table_path, index=False, encoding="utf-8-sig")

        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(table_path))
        mlflow.log_artifacts(str(plots_dir), artifact_path="plots")

    return summary_metrics


def main(argv=None):
    """Point d'entrée CLI pour l'évaluation finale."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("evaluate")
    models_root = Path(args.models_dir) if args.models_dir else paths(params).get("models", Path("models"))
    filter_names = (
        {m.strip() for m in args.models.split(",") if m.strip()} if args.models else None
    )
    return evaluate_all(params, models_root, filter_names=filter_names, log=log)


if __name__ == "__main__":
    main()
