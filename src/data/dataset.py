"""Dataset multimodal : lit data/processed (aucun prétraitement dupliqué, aucun nouveau split)."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils import paths

STRUCT_COLS = ["years_experience", "degree_idx", "test_score", "has_test", "skill_match"]
CONT = ["years_experience", "degree_idx", "test_score", "skill_match"]


def struct_frame(df, degrees):
    return pd.DataFrame({
        "years_experience": df["years_experience"],
        "degree_idx": df["degree_level"].map({d: i for i, d in enumerate(degrees)}),
        "test_score": df["test_score"],
        "has_test": df["has_test"],
        "skill_match": df["skill_match"]})


def fit_scaler(p):
    """Moyennes / écarts-types calculés sur le TRAIN uniquement (pas de fuite vers val/test)."""
    P = paths(p)
    tr = struct_frame(pd.read_csv(P["processed"] / "train.csv"), p["structured"]["degrees"])
    emb = np.load(P["processed"] / "emb_train.npy")
    return {"mean": tr[CONT].mean().to_dict(), "std": tr[CONT].std().replace(0, 1).to_dict(),
            "emb_mean": emb.mean(0), "emb_std": emb.std(0) + 1e-6}


class MultimodalDataset(Dataset):
    """Renvoie {'inputs': {text, structured}, 'mask': {text, structured}, 'y'}.

    Masque = présence de la modalité (1.0) ; l'absence du seul test_score est portée par la
    variable has_test à l'intérieur du vecteur structuré (valeur manquante mise à 0 après standardisation).
    """

    def __init__(self, split, p, train=False, scaler=None):
        P = paths(p)
        df = pd.read_csv(P["processed"] / f"{split}.csv")
        emb = np.load(P["processed"] / f"emb_{split}.npy")
        sc = scaler or fit_scaler(p)
        x = struct_frame(df, p["structured"]["degrees"])
        for c in CONT:
            x[c] = (x[c] - sc["mean"][c]) / sc["std"][c]
        x["test_score"] = x["test_score"].fillna(0.0)
        self.s = torch.tensor(x[STRUCT_COLS].to_numpy(np.float32))
        self.t = torch.tensor(((emb - sc["emb_mean"]) / sc["emb_std"]).astype(np.float32))
        self.y = torch.tensor(df["label"].to_numpy(np.float32))
        self.has_test = torch.tensor(df["has_test"].to_numpy(np.float32))
        self.train, self.aug = train, p["train"]["aug"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        t, s = self.t[i], self.s[i].clone()
        if self.train:      # augmentations cohérentes : on ne touche ni aux années ni au diplôme (cités dans le texte)
            t = t + torch.randn_like(t) * self.aug["text_noise"]
            if self.has_test[i] > 0:
                s[2] = s[2] + torch.randn(()) * self.aug["test_noise"]
        one = torch.tensor(1.0)
        return {"inputs": {"text": t, "structured": s}, "mask": {"text": one, "structured": one}, "y": self.y[i]}


def collate_fn(batch):
    """Empile par modalité (embeddings de taille fixe : pas de padding nécessaire)."""
    return {"inputs": {k: torch.stack([b["inputs"][k] for b in batch]) for k in ("text", "structured")},
            "mask": {k: torch.stack([b["mask"][k] for b in batch]) for k in ("text", "structured")},
            "y": torch.stack([b["y"] for b in batch])}