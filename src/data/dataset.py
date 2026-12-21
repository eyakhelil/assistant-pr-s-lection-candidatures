"""Dataset PyTorch multimodal (embeddings texte + variables structurées) et DataLoaders reproductibles."""
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from src.utils import load_params, paths

STRUCT_COLS = ["years_experience", "degree_idx", "test_filled", "has_test", "skill_match"]
VALID_SPLITS = ("train", "val", "test")
DEFAULT_TEST_FILL = 65.0


def _build_struct_matrix(df, params):
    """Extrait les variables structurées dans l'ordre attendu (en excluant d'éventuelles drop_cols)."""
    degrees = params["structured"]["degrees"]
    degree_map = {d: float(i) for i, d in enumerate(degrees)}
    test_fill = float(params["structured"].get("test_fill", DEFAULT_TEST_FILL))
    drop_cols = set(params["structured"].get("drop_cols", []))

    cols_data = {
        "years_experience": df["years_experience"].to_numpy(dtype=np.float32),
        "degree_idx": df["degree_level"].map(degree_map).to_numpy(dtype=np.float32),
        "test_filled": df["test_score"].fillna(test_fill).to_numpy(dtype=np.float32),
        "has_test": df["has_test"].to_numpy(dtype=np.float32),
        "skill_match": df["skill_match"].to_numpy(dtype=np.float32),
    }
    active = [c for c in STRUCT_COLS if c not in drop_cols]
    return np.column_stack([cols_data[c] for c in active]).astype(np.float32)


def _compute_stats(struct_matrix):
    """Calcule moyenne et écart-type par colonne en protégeant contre une variance nulle."""
    mean = np.nanmean(struct_matrix, axis=0).astype(np.float32)
    std = np.nanstd(struct_matrix, axis=0).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return mean, std


def _seed_worker(worker_id):
    """Initialise les générateurs NumPy, Python et Dataset de chaque worker DataLoader."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    info = get_worker_info()
    if info is not None and getattr(info.dataset, "_rng", None) is not None:
        info.dataset._rng.manual_seed(int(torch.initial_seed()))


class MultimodalDataset(Dataset):
    """Dataset multimodal lisant les fichiers déjà prétraités dans data/processed.

    Chaque item renvoie :
    ``{"inputs": {"text": tensor(d_text), "struct": tensor(5)},
       "mask": {"text": 1.0, "struct": 1.0 ou 0.0}, "y": float}``
    """

    def __init__(self, split, params=None, transforms=None, train=False, stats=None, seed=None):
        if split not in VALID_SPLITS:
            raise ValueError(f"Split inconnu '{split}' ; attendu parmi {VALID_SPLITS}")

        self.split = split
        self.params = params if params is not None else load_params()
        self.transforms = transforms
        self.train = bool(train)
        self._rng = torch.Generator().manual_seed(int(seed)) if seed is not None else None

        processed_dir = paths(self.params)["processed"]
        df = pd.read_csv(processed_dir / f"{split}.csv")
        emb = np.load(processed_dir / f"emb_{split}.npy").astype(np.float32)
        if len(df) != len(emb):
            raise ValueError(
                f"Désalignement sur '{split}' : {len(df)} lignes CSV vs {len(emb)} embeddings"
            )

        self.d_text = int(emb.shape[1])
        self.candidate_ids = df["candidate_id"].tolist()
        self.emb = emb
        drop_cols = set(self.params["structured"].get("drop_cols", []))
        self.struct_cols = [c for c in STRUCT_COLS if c not in drop_cols]
        self.raw_struct = _build_struct_matrix(df, self.params)
        self.y = df["label"].to_numpy(dtype=np.float32)

        # Statistiques de standardisation calculées uniquement sur le split train (aucune fuite).
        if stats is not None:
            self.mean = np.asarray(stats[0], dtype=np.float32)
            self.std = np.asarray(stats[1], dtype=np.float32)
        elif split == "train":
            self.mean, self.std = _compute_stats(self.raw_struct)
        else:
            train_df = pd.read_csv(processed_dir / "train.csv")
            train_struct = _build_struct_matrix(train_df, self.params)
            self.mean, self.std = _compute_stats(train_struct)
        self.stats = (self.mean, self.std)

        # Masques par modalité : dépendent uniquement de la finitude des vecteurs d'entrée
        # (si test_score manque, test_filled est imputé et has_test=0 reste une feature).
        self.mask_text = np.isfinite(self.emb).all(axis=1).astype(np.float32)
        self.mask_struct = np.isfinite(self.raw_struct).all(axis=1).astype(np.float32)
        self._has_test_raw = df["has_test"].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def _augment_raw_struct(self, raw_s, has_test):
        """Applique un bruit gaussien léger sur years_experience et test_score uniquement.

        Contraintes de cohérence et de préservation du label :
        - Seules les variables continues (years_experience et test_score si présent) sont bruitées
          légèrement : degree_idx, skill_match et has_test restent inchangés car ils reflètent
          directement le texte du CV (diplôme/compétences) ou la présence réelle du test.
        - Le bruit sur years_experience est borné à [-years_tolerance/2, +years_tolerance/2] et
          clippé dans [0, max_experience] pour ne jamais contredire l'expérience extraite du texte.
        - Les amplitudes faibles (<< écart-type) préservent la sémantique du label d'origine.
        """
        aug = self.params.get("augment", {})
        years_std = float(aug.get("years_noise_std", 0.15))
        test_std = float(aug.get("test_noise_std", 1.0))
        max_exp = float(self.params["structured"]["max_experience"])
        years_tol = float(self.params["quality"]["years_tolerance"])

        if years_std > 0 and "years_experience" in self.struct_cols:
            y_idx = self.struct_cols.index("years_experience")
            delta_y = float(torch.randn(1, generator=self._rng).item() * years_std)
            half_tol = 0.5 * years_tol
            delta_y = max(-half_tol, min(half_tol, delta_y))
            raw_s[y_idx] = float(np.clip(raw_s[y_idx] + delta_y, 0.0, max_exp))

        if has_test and test_std > 0 and "test_filled" in self.struct_cols:
            t_idx = self.struct_cols.index("test_filled")
            delta_t = float(torch.randn(1, generator=self._rng).item() * test_std)
            delta_t = max(-2.0 * test_std, min(2.0 * test_std, delta_t))
            raw_s[t_idx] = float(np.clip(raw_s[t_idx] + delta_t, 0.0, 100.0))
        return raw_s

    def _augment_text_emb(self, text_tensor):
        """Applique un dropout léger sur l'embedding texte sans altérer le sens global ni le label.

        Un taux faible (p=0.05 par défaut, mis à l'échelle par 1/(1-p)) préserve l'information
        sémantique globale du CV (compétences, diplôme, expérience) et garde la cohérence avec
        la modalité structurée ainsi que la validité du label.
        """
        p_drop = float(self.params.get("augment", {}).get("text_dropout", 0.05))
        if p_drop > 0.0:
            keep = 1.0 - p_drop
            mask = (torch.rand(text_tensor.shape, generator=self._rng) >= p_drop).to(text_tensor.dtype)
            return text_tensor * (mask / keep)
        return text_tensor

    def __getitem__(self, idx):
        emb_np = np.nan_to_num(self.emb[idx], nan=0.0).copy()
        text = torch.from_numpy(emb_np).to(torch.float32)

        raw_s = self.raw_struct[idx].copy()
        m_text = float(self.mask_text[idx])
        m_struct = float(self.mask_struct[idx])

        if self.train and self.transforms is None:
            if m_struct == 1.0:
                # Le bruit sur test_score ne s'applique que si le test est réellement présent (has_test == 1).
                raw_s = self._augment_raw_struct(raw_s, has_test=(self._has_test_raw[idx] == 1.0))
            if m_text == 1.0:
                text = self._augment_text_emb(text)

        clean_s = np.nan_to_num(raw_s, nan=0.0)
        struct_std = (clean_s - self.mean) / self.std
        struct = torch.from_numpy(struct_std.astype(np.float32))

        item = {
            "inputs": {"text": text, "struct": struct},
            "mask": {"text": m_text, "struct": m_struct},
            "y": float(self.y[idx]),
        }
        if self.train and self.transforms is not None:
            item = self.transforms(item)
        return item


def collate_fn(batch):
    """Empile un batch par modalité et met à zéro toute modalité absente avec son masque."""
    if not batch:
        raise ValueError("Impossible d'assembler un batch vide")

    modalities = list(batch[0]["inputs"].keys())
    stacked_inputs = {}
    stacked_masks = {}

    for mod in modalities:
        ref = next((item["inputs"][mod] for item in batch if item["inputs"][mod] is not None), None)
        if ref is None:
            raise ValueError(f"Modalité '{mod}' absente sur l'ensemble du batch")
        ref_t = torch.as_tensor(ref, dtype=torch.float32)

        tensors = []
        masks = []
        for item in batch:
            val = item["inputs"][mod]
            m = float(item.get("mask", {}).get(mod, 1.0 if val is not None else 0.0))
            if val is None or m == 0.0:
                tensors.append(torch.zeros_like(ref_t))
                masks.append(0.0)
                continue
            t = torch.as_tensor(val, dtype=torch.float32)
            if not torch.isfinite(t).all():
                tensors.append(torch.zeros_like(ref_t))
                masks.append(0.0)
            else:
                tensors.append(t)
                masks.append(m)

        stacked_inputs[mod] = torch.stack(tensors, dim=0)
        stacked_masks[mod] = torch.tensor(masks, dtype=torch.float32)

    y = torch.tensor([float(item["y"]) for item in batch], dtype=torch.float32)
    return {"inputs": stacked_inputs, "mask": stacked_masks, "y": y}


def get_dataloaders(params=None, batch_size=32, seed=None, num_workers=0, splits=None, stats=None):
    """Construit les DataLoaders demandés avec graine fixée et stats issues du train."""
    params = params if params is not None else load_params()
    seed = int(params["seed"] if seed is None else seed)
    wanted = tuple(VALID_SPLITS if splits is None else splits)

    generator = torch.Generator()
    generator.manual_seed(seed)

    common = {
        "batch_size": batch_size,
        "collate_fn": collate_fn,
        "num_workers": num_workers,
        "worker_init_fn": _seed_worker,
    }

    loaders = {}
    train_stats = stats
    if "train" in wanted:
        train_ds = MultimodalDataset("train", params=params, train=True, stats=train_stats, seed=seed)
        train_stats = train_ds.stats
        loaders["train"] = DataLoader(train_ds, shuffle=True, generator=generator, **common)

    for sp in ("val", "test"):
        if sp in wanted:
            ds = MultimodalDataset(sp, params=params, train=False, stats=train_stats)
            train_stats = ds.stats
            loaders[sp] = DataLoader(ds, shuffle=False, **common)
    return loaders
