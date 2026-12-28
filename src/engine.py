"""Fonctions partagées par train.py, evaluate.py et les tests."""
import hashlib
import os
import random
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import MultimodalDataset, collate_fn
from src.models.multimodal import MultimodalModel


def model_cfg_path():
    return os.environ.get("MODEL_CFG", "configs/model.yaml")


def load_model_cfg(name):
    with open(model_cfg_path(), encoding="utf-8") as f:
        y = yaml.safe_load(f)
    cfg = {**y["base"], **y["models"][name]}
    cfg["name"] = name
    return cfg


def set_determinism(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader(split, p, train, seed=0, scaler=None):
    ds = MultimodalDataset(split, p, train=train, scaler=scaler)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=p["train"]["batch_size"], shuffle=train, collate_fn=collate_fn, generator=g)


def build_model(cfg, ds):
    return MultimodalModel(cfg, ds.t.shape[1], ds.s.shape[1])


def compute_loss(out, y, cfg, pos_weight):
    def bce(logit):
        return F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
    loss = bce(out["logit"])
    if out["aux_t"] is not None and cfg["aux_loss_weight"] > 0:
        loss = loss + cfg["aux_loss_weight"] * (bce(out["aux_t"]) + bce(out["aux_s"]))
    return loss


def predict(model, loader, force_absent=()):
    model.eval()
    probs, ys, gates = [], [], []
    with torch.no_grad():
        for b in loader:
            out = model(b["inputs"], b["mask"], force_absent)
            probs.append(torch.sigmoid(out["logit"]))
            ys.append(b["y"])
            if out["gate"] is not None:
                gates.append(out["gate"].mean(1))
    cat = lambda xs: torch.cat(xs).numpy()  # noqa: E731
    return cat(probs), cat(ys), (cat(gates) if gates else None)


def auc(y, p):
    return float(roc_auc_score(y, p))


def traceability():
    """Hash du commit Git + hash des sorties DVC des données (stages split et embed de dvc.lock)."""
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        git = "no-commit"
    data = "no-dvc-lock"
    if os.path.exists("dvc.lock"):
        with open("dvc.lock", encoding="utf-8") as f:
            lock = yaml.safe_load(f)
        md5s = [o["md5"] for s in ("split", "embed") for o in lock.get("stages", {}).get(s, {}).get("outs", [])]
        data = hashlib.md5("".join(sorted(md5s)).encode()).hexdigest()
    return git, data