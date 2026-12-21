"""Entraînement des modèles multimodaux et unimodaux avec suivi MLflow et early stopping."""
import argparse
from contextlib import nullcontext
import copy
import json
import os
import time
import tracemalloc
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from src.data.dataset import collate_fn, get_dataloaders
from src.models import build_model, compute_loss
from src.tracking import log_model_params_and_tags, mlflow_run
from src.utils import get_logger, load_params, paths, set_seed


def parse_args(argv=None):
    """Analyse les arguments CLI de l'entraînement."""
    parser = argparse.ArgumentParser(description="Entraînement multimodal (projet6)")
    parser.add_argument("--model-config", default="configs/model.yaml", help="Chemin vers model.yaml")
    parser.add_argument("--run-name", default=None, help="Nom logique du modèle/run")
    parser.add_argument(
        "--modalities",
        default=None,
        help="Surcharge des modalités : text, struct ou text,struct",
    )
    parser.add_argument(
        "--fusion",
        default=None,
        choices=["concat", "late", "gmu"],
        help="Surcharge de la stratégie de fusion",
    )
    parser.add_argument("--seed", type=int, default=None, help="Surcharge d'une graine unique")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Mode fumée CI : 1 époque sur un petit échantillon sur CPU",
    )
    return parser.parse_args(argv)


def resolve_model_name(cfg, run_name=None):
    """Détermine le nom canonique du modèle à partir de --run-name ou de la config."""
    if run_name:
        return run_name
    modalities = list(cfg.get("modalities", ["text", "struct"]))
    if modalities == ["text"]:
        return "unimodal_text"
    if modalities == ["struct"]:
        return "unimodal_struct"
    return f"fusion_{cfg.get('fusion', {}).get('name', 'gmu')}"


def _apply_overrides(cfg, args):
    """Applique les surcharges CLI (--modalities, --fusion, --seed) à une copie de cfg."""
    cfg = copy.deepcopy(cfg)
    if args.modalities:
        cfg["modalities"] = [m.strip() for m in args.modalities.split(",") if m.strip()]
    if args.fusion:
        cfg.setdefault("fusion", {})["name"] = args.fusion
    if args.seed is not None:
        cfg.setdefault("train", {})["seeds"] = [int(args.seed)]
    return cfg


def _set_all_seeds(seed):
    """Fixe les graines Python, NumPy et PyTorch avec mode déterministe."""
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _get_memory_mb(device):
    """Mesure l'empreinte mémoire courante (CUDA si GPU, pic tracemalloc/RSS sinon)."""
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    if os.name == "posix":
        status = Path("/proc/self/status")
        if status.exists():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return float(int(line.split()[1]) / 1024.0)
    if tracemalloc.is_tracing():
        _, peak = tracemalloc.get_traced_memory()
        return float(peak / (1024**2))
    return 0.0


def _move_batch(batch, device):
    """Déplace les tenseurs d'un batch vers le périphérique cible."""
    inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
    mask = {k: v.to(device) for k, v in batch["mask"].items()}
    y = batch["y"].to(device)
    return inputs, mask, y


def _safe_auc(y_true, y_prob):
    """Calcule l'AUC ROC avec repli à 0.5 si une seule classe est présente."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


@torch.no_grad()
def evaluate_split(model, loader, cfg, device, mask_modality=None):
    """Évalue perte et AUC sur un DataLoader (en masquant optionnellement une modalité)."""
    model.eval()
    losses = []
    probs = []
    targets = []

    for batch in loader:
        inputs, mask, y = _move_batch(batch, device)
        if mask_modality is not None and mask_modality in inputs:
            inputs[mask_modality] = torch.zeros_like(inputs[mask_modality])
            mask[mask_modality] = torch.zeros_like(mask[mask_modality])
        out = model(inputs, mask)
        loss = compute_loss(out, y, cfg)
        losses.append(float(loss.item()) * y.size(0))
        probs.append(torch.sigmoid(out["logit"]).cpu().numpy())
        targets.append(y.cpu().numpy())

    y_true = np.concatenate(targets)
    y_prob = np.concatenate(probs)
    mean_loss = float(sum(losses) / max(len(y_true), 1))
    return mean_loss, _safe_auc(y_true, y_prob)


def _build_optimizer(model, train_cfg):
    """Construit AdamW avec taux d'apprentissage différencié (encodeurs vs fusion/tête)."""
    lr_enc = float(train_cfg["lr"])
    lr_fus = float(train_cfg.get("lr_fusion", lr_enc))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))

    enc_params = [p for p in model.encoders.parameters() if p.requires_grad]
    enc_params += [p for p in model.absent_tokens.parameters() if p.requires_grad]

    fus_params = []
    for mod in (model.fusion, model.head, model.aux_heads):
        if mod is not None:
            fus_params.extend(p for p in mod.parameters() if p.requires_grad)

    groups = []
    if enc_params:
        groups.append({"params": enc_params, "lr": lr_enc})
    if fus_params:
        groups.append({"params": fus_params, "lr": lr_fus})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def _prepare_smoke_loaders(loaders):
    """Réduit train et val à un petit échantillon pour l'exécution de fumée CI."""
    train_sub = Subset(loaders["train"].dataset, range(min(32, len(loaders["train"].dataset))))
    val_sub = Subset(loaders["val"].dataset, range(min(16, len(loaders["val"].dataset))))
    return {
        "train": DataLoader(train_sub, batch_size=8, shuffle=False, collate_fn=collate_fn),
        "val": DataLoader(val_sub, batch_size=8, shuffle=False, collate_fn=collate_fn),
    }


def train_seed(
    cfg,
    params,
    model_config_path,
    model_name,
    seed,
    smoke=False,
    log=None,
    models_dir=None,
    epoch_callback=None,
    log_mlflow=True,
):
    """Entraîne un modèle pour une graine donnée, sauvegarde le meilleur modèle et logge MLflow."""
    _set_all_seeds(seed)
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda")
    if device.type == "cpu" and not tracemalloc.is_tracing():
        tracemalloc.start()

    train_cfg = cfg["train"]
    batch_size = int(train_cfg["batch_size"])
    epochs = 1 if smoke else int(train_cfg["epochs"])
    patience = 1 if smoke else int(train_cfg["patience"])

    # Le split test n'est JAMAIS chargé ni utilisé pendant l'entraînement.
    loaders = get_dataloaders(params, batch_size=batch_size, seed=seed, splits=("train", "val"))
    train_stats = loaders["train"].dataset.stats
    d_text = loaders["train"].dataset.d_text
    d_struct = int(loaders["train"].dataset.raw_struct.shape[1])
    if smoke:
        loaders = _prepare_smoke_loaders(loaders)

    model = build_model(cfg, d_text=d_text, d_struct=d_struct).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = _build_optimizer(model, train_cfg)

    sched_type = str(train_cfg.get("scheduler", "plateau")).lower()
    if sched_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=max(1, patience // 2)
        )

    models_root = Path(models_dir) if models_dir else paths(params).get("models", Path("models"))
    out_dir = models_root / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"seed_{seed}.pt"

    run_label = f"{model_name}_smoke_seed{seed}" if smoke else f"{model_name}_seed{seed}"
    best_val_auc = -1.0
    best_state = None
    epochs_no_improve = 0
    epoch_times = []

    ctx = mlflow_run(params, run_name=run_label) if log_mlflow else nullcontext()
    with ctx:
        if log_mlflow:
            log_model_params_and_tags(
                cfg, seed=seed, extra_params={"smoke": smoke, "model_name": model_name}
            )
            mlflow.log_metric("n_params", n_params)

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            tr_losses = []
            tr_count = 0

            for batch in loaders["train"]:
                inputs, mask, y = _move_batch(batch, device)
                optimizer.zero_grad()
                out = model(inputs, mask)
                loss = compute_loss(out, y, cfg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                tr_losses.append(float(loss.item()) * y.size(0))
                tr_count += y.size(0)

            train_loss = float(sum(tr_losses) / max(tr_count, 1))
            val_loss, val_auc = evaluate_split(model, loaders["val"], cfg, device)
            dt = time.perf_counter() - t0
            epoch_times.append(dt)
            mem_mb = _get_memory_mb(device)

            if sched_type == "cosine":
                scheduler.step()
            else:
                scheduler.step(val_auc)

            if log_mlflow:
                mlflow.log_metrics(
                    {"train_loss": train_loss, "val_loss": val_loss, "val_auc": val_auc},
                    step=epoch,
                )
            if log is not None:
                log.info(
                    json.dumps({
                        "model": model_name,
                        "seed": seed,
                        "epoch": epoch,
                        "train_loss": round(train_loss, 4),
                        "val_loss": round(val_loss, 4),
                        "val_auc": round(val_auc, 4),
                        "time_s": round(dt, 3),
                        "mem_mb": round(mem_mb, 2),
                        "n_params": n_params,
                    })
                )

            if val_auc > best_val_auc or best_state is None:
                best_val_auc = val_auc
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            # Callback par époque (ex: report + pruning Optuna) avant éventuel arrêt anticipé.
            if epoch_callback is not None:
                epoch_callback(epoch, val_auc, val_loss)

            if epochs_no_improve >= patience:
                break

        model.load_state_dict(best_state)
        _, val_auc_no_text = evaluate_split(model, loaders["val"], cfg, device, mask_modality="text")
        _, val_auc_no_struct = evaluate_split(model, loaders["val"], cfg, device, mask_modality="struct")
        mean_epoch_time = float(np.mean(epoch_times))

        torch.save(
            {
                "model_state_dict": best_state,
                "model_cfg": cfg,
                "d_text": d_text,
                "d_struct": d_struct,
                "seed": seed,
                "model_name": model_name,
                "best_val_auc": best_val_auc,
                "n_params": n_params,
                "mean_epoch_time": mean_epoch_time,
                "stats": train_stats,
            },
            ckpt_path,
        )

        if log_mlflow:
            mlflow.log_metrics({
                "best_val_auc": best_val_auc,
                "mean_epoch_time": mean_epoch_time,
                "val_auc_no_text": val_auc_no_text,
                "val_auc_no_struct": val_auc_no_struct,
            })
            mlflow.log_artifact(str(ckpt_path))
            if model_config_path and Path(model_config_path).exists():
                mlflow.log_artifact(str(model_config_path))

        if log is not None:
            log.info(
                json.dumps({
                    "event": "imbalance_check",
                    "model": model_name,
                    "seed": seed,
                    "best_val_auc": round(best_val_auc, 4),
                    "val_auc_no_text": round(val_auc_no_text, 4),
                    "val_auc_no_struct": round(val_auc_no_struct, 4),
                    "n_params": n_params,
                })
            )

    return {
        "model_name": model_name,
        "seed": seed,
        "ckpt_path": str(ckpt_path),
        "best_val_auc": best_val_auc,
        "val_auc_no_text": val_auc_no_text,
        "val_auc_no_struct": val_auc_no_struct,
        "n_params": n_params,
        "mean_epoch_time": mean_epoch_time,
    }


def main(argv=None):
    """Point d'entrée CLI pour l'entraînement multi-graines."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("train")

    with open(args.model_config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = _apply_overrides(cfg, args)

    model_name = resolve_model_name(cfg, args.run_name)
    seeds = [int(s) for s in cfg["train"]["seeds"]]
    if args.smoke:
        seeds = seeds[:1]

    results = []
    for seed in seeds:
        res = train_seed(
            cfg=cfg,
            params=params,
            model_config_path=args.model_config,
            model_name=model_name,
            seed=seed,
            smoke=args.smoke,
            log=log,
        )
        results.append(res)
    return results


if __name__ == "__main__":
    main()
