"""Entraînement reproductible de tous les modèles x graines, suivi MLflow.

Le TEST n'est jamais chargé ici : sélection du modèle sur la validation uniquement.
"""
import copy
import json
import time
from pathlib import Path

import mlflow
import torch
import torch.nn.functional as F

from src.engine import (auc, build_model, compute_loss, load_model_cfg, make_loader, model_cfg_path, predict,
                        set_determinism, traceability)
from src.utils import get_logger, load_params


def train_one(name, seed, p, log, cfg_override=None, train_override=None,
              epoch_callback=None, save_model=True, run_tags=None, checkpoint_prefix=None):
    cfg, tp = load_model_cfg(name), p["train"]
    if cfg_override:
        cfg = {**cfg, **cfg_override}
    if train_override:
        tp = {**tp, **train_override}
    set_determinism(seed)
    tr, va = make_loader("train", p, True, seed), make_loader("val", p, False, seed)
    model = build_model(cfg, tr.dataset)
    enc = [q for n, q in model.named_parameters() if n.startswith(("enc_", "absent_"))]
    rest = [q for n, q in model.named_parameters() if not n.startswith(("enc_", "absent_"))]
    if cfg["freeze_encoders"]:
        for q in enc:
            q.requires_grad = False
    opt = torch.optim.AdamW([{"params": enc, "lr": tp["lr_encoder"]}, {"params": rest, "lr": tp["lr_fusion"]}],
                            weight_decay=tp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    y = tr.dataset.y
    pos_weight = (len(y) - y.sum()) / y.sum().clamp(min=1.0)       # déséquilibre de classes
    n_params = sum(q.numel() for q in model.parameters())
    git, data = traceability()
    if save_model:
        Path("models").mkdir(exist_ok=True)
    best, best_state, bad, history = -1.0, None, 0, []
    with mlflow.start_run(run_name=f"{name}_seed{seed}", nested=mlflow.active_run() is not None):
        tags = {"model_type": cfg["tag"], "model_name": name, "author": "binome-projet6",
                "git_commit": git, "data_version": data, "phase": "train"}
        if run_tags:
            tags.update(run_tags)
        mlflow.set_tags(tags)
        mlflow.log_params({**{f"model.{k}": v for k, v in cfg.items()},
                           **{f"train.{k}": v for k, v in tp.items() if k != "aug"},
                           "seed": seed, "n_params": n_params})
        mlflow.log_artifact(model_cfg_path())
        for epoch in range(1, tp["epochs"] + 1):
            t0 = time.time()
            model.train()
            tot = 0.0
            for b in tr:
                opt.zero_grad()
                loss = compute_loss(model(b["inputs"], b["mask"]), b["y"], cfg, pos_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tp["grad_clip"])
                opt.step()
                tot += loss.item() * len(b["y"])
            probs, yv, _ = predict(model, va)
            val_auc = auc(yv, probs)
            val_loss = F.binary_cross_entropy(torch.tensor(probs).clamp(1e-6, 1 - 1e-6), torch.tensor(yv)).item()
            sched.step(val_auc)
            rec = {"epoch": epoch, "train_loss": tot / len(y), "val_loss": val_loss, "val_auc": val_auc,
                   "sec": time.time() - t0}
            history.append(rec)
            mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch)
            log.info("%s s%d ep%d loss=%.4f val_auc=%.4f", name, seed, epoch, rec["train_loss"], val_auc)
            if epoch_callback is not None:
                epoch_callback(epoch, val_auc)
            if val_auc > best:
                best, best_state, bad = val_auc, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= tp["patience"]:
                    log.info("arrêt anticipé à l'époque %d", epoch)
                    break
        mlflow.log_metric("best_val_auc", best)
        if save_model:
            prefix = checkpoint_prefix or name
            ckpt = Path("models") / f"{prefix}_seed{seed}.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": best_state, "cfg": cfg}, ckpt)
            with open(Path("models") / f"{prefix}_seed{seed}.json", "w", encoding="utf-8") as f:
                json.dump({"history": history, "best_val_auc": best, "n_params": n_params}, f)
            mlflow.log_artifact(str(ckpt))
    return best


if __name__ == "__main__":
    from src.utils import write_stats
    p = load_params()
    log = get_logger("train")
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    summary = {}
    for name in p["train"]["models"]:
        scores = [train_one(name, seed, p, log) for seed in p["train"]["seeds"]]
        summary[name] = {"mean_val_auc": float(sum(scores) / len(scores)), "seeds": p["train"]["seeds"]}
    write_stats(p, "train", summary)
