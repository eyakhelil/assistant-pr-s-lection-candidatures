"""Tests du Dataset multimodal, de collate_fn et des DataLoaders."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.data import MultimodalDataset, collate_fn, get_dataloaders  # noqa: E402
from src.data.dataset import _build_struct_matrix, _compute_stats  # noqa: E402


@pytest.fixture(scope="session")
def processed_dir(params):
    """Vérifie la présence de data/processed (CSV + embeddings .npy) ou ignore le test."""
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val", "test")] + [
        f"emb_{s}.npy" for s in ("train", "val", "test")
    ]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant les tests de données (make ci / dvc repro)")
    return d


def test_real_batch_shapes(params, processed_dir):
    d_text = int(np.load(processed_dir / "emb_train.npy").shape[1])
    loaders = get_dataloaders(params, batch_size=16, seed=params["seed"])
    for split_name, loader in loaders.items():
        batch = next(iter(loader))
        bs = batch["y"].shape[0]
        assert 0 < bs <= 16, f"taille de batch inattendue pour {split_name}"
        assert batch["inputs"]["text"].shape == (bs, d_text)
        assert batch["inputs"]["struct"].shape == (bs, 5)
        assert batch["mask"]["text"].shape == (bs,)
        assert batch["mask"]["struct"].shape == (bs,)
        assert batch["y"].shape == (bs,)
        assert batch["inputs"]["text"].dtype == torch.float32
        assert batch["inputs"]["struct"].dtype == torch.float32
        assert batch["mask"]["text"].dtype == torch.float32
        assert batch["mask"]["struct"].dtype == torch.float32
        assert batch["y"].dtype == torch.float32
        assert torch.isfinite(batch["inputs"]["text"]).all()
        assert torch.isfinite(batch["inputs"]["struct"]).all()


def test_masks_correct_on_real_data(params, processed_dir, splits):
    ds_val = MultimodalDataset("val", params=params, train=False)
    df_val = splits["val"]
    assert (df_val["has_test"] == 0).any(), "le split val doit contenir des tests manquants"

    for i in range(len(ds_val)):
        item = ds_val[i]
        assert item["mask"]["text"] == 1.0
        # Toutes les colonnes structurées sont finies (test_score NaN est imputé), donc mask_struct = 1.0.
        assert item["mask"]["struct"] == 1.0

    batch = collate_fn([ds_val[i] for i in range(len(ds_val))])
    assert torch.equal(batch["mask"]["text"], torch.ones(len(ds_val)))
    assert torch.equal(batch["mask"]["struct"], torch.ones(len(ds_val)))

    # Vérifie que has_test=0 n'efface plus la modalité structurée et reste encodé en entrée.
    no_test = torch.from_numpy((df_val["has_test"] == 0).to_numpy())
    has_test_mask = ~no_test
    assert not torch.all(batch["inputs"]["struct"][no_test] == 0.0)
    assert batch["inputs"]["struct"][no_test, 3].max() < batch["inputs"]["struct"][has_test_mask, 3].min()


def test_mask_struct_depends_only_on_finiteness(params, tmp_path):
    """Vérifie que mask_struct vaut 0 uniquement si une variable structurée est non finie."""
    from copy import deepcopy
    import pandas as pd

    p = deepcopy(params)
    proc = tmp_path / "processed"
    proc.mkdir()
    p["paths"]["processed"] = str(proc)

    # Ligne 0 : test_score manquant (has_test=0) mais variables finies -> mask_struct == 1.0.
    # Ligne 1 : years_experience manquant (NaN) -> mask_struct == 0.0.
    # Ligne 2 : toutes les variables valides -> mask_struct == 1.0.
    df = pd.DataFrame({
        "candidate_id": ["c0", "c1", "c2"],
        "years_experience": [4.0, np.nan, 7.0],
        "degree_level": ["master", "bachelor", "phd"],
        "test_score": [np.nan, 72.0, 81.0],
        "has_test": [0, 1, 1],
        "skill_match": [3, 2, 5],
        "label": [0, 1, 1],
    })
    df.to_csv(proc / "train.csv", index=False)
    np.save(proc / "emb_train.npy", np.ones((3, 4), dtype=np.float32))

    ds = MultimodalDataset("train", params=p, train=False)
    assert ds[0]["mask"]["struct"] == 1.0
    assert ds[1]["mask"]["struct"] == 0.0
    assert ds[2]["mask"]["struct"] == 1.0

    batch = collate_fn([ds[0], ds[1], ds[2]])
    assert torch.equal(batch["mask"]["struct"], torch.tensor([1.0, 0.0, 1.0]))
    assert not torch.all(batch["inputs"]["struct"][0] == 0.0)
    assert torch.all(batch["inputs"]["struct"][1] == 0.0)


def test_collate_fn_absent_modalities():
    b = [
        {
            "inputs": {"text": torch.ones(8), "struct": torch.full((5,), 2.0)},
            "mask": {"text": 1.0, "struct": 1.0},
            "y": 1.0,
        },
        {
            "inputs": {"text": None, "struct": torch.full((5,), 3.0)},
            "mask": {"text": 0.0, "struct": 1.0},
            "y": 0.0,
        },
        {
            "inputs": {"text": torch.full((8,), 4.0), "struct": None},
            "mask": {"text": 1.0, "struct": 0.0},
            "y": 1.0,
        },
    ]
    out = collate_fn(b)
    assert out["inputs"]["text"].shape == (3, 8)
    assert out["inputs"]["struct"].shape == (3, 5)
    assert torch.equal(out["mask"]["text"], torch.tensor([1.0, 0.0, 1.0]))
    assert torch.equal(out["mask"]["struct"], torch.tensor([1.0, 1.0, 0.0]))
    assert torch.all(out["inputs"]["text"][1] == 0.0)
    assert torch.all(out["inputs"]["struct"][2] == 0.0)
    assert torch.equal(out["y"], torch.tensor([1.0, 0.0, 1.0]))


def test_no_common_candidates_between_splits(params, processed_dir):
    ids = {
        s: set(MultimodalDataset(s, params=params, train=False).candidate_ids)
        for s in ("train", "val", "test")
    }
    assert ids["train"].isdisjoint(ids["val"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["val"].isdisjoint(ids["test"])


def test_standardization_stats_from_train_only(params, processed_dir, splits):
    train_mat = _build_struct_matrix(splits["train"], params)
    exp_mean, exp_std = _compute_stats(train_mat)

    ds_train = MultimodalDataset("train", params=params, train=False)
    ds_val = MultimodalDataset("val", params=params, train=False)
    ds_test = MultimodalDataset("test", params=params, train=False)

    for ds in (ds_train, ds_val, ds_test):
        assert np.allclose(ds.mean, exp_mean)
        assert np.allclose(ds.std, exp_std)

    # Vérifie que les stats ne viennent pas de val/test (leurs moyennes diffèrent du train)
    val_mean, _ = _compute_stats(_build_struct_matrix(splits["val"], params))
    assert not np.allclose(ds_val.mean, val_mean)

    loaders = get_dataloaders(params, batch_size=16, seed=params["seed"])
    assert np.allclose(loaders["val"].dataset.mean, loaders["train"].dataset.mean)
    assert np.allclose(loaders["test"].dataset.std, loaders["train"].dataset.std)


def test_augmentations_train_only_and_reproducibility(params, processed_dir):
    ds_eval = MultimodalDataset("train", params=params, train=False)
    a0 = ds_eval[0]
    a1 = ds_eval[0]
    assert torch.equal(a0["inputs"]["text"], a1["inputs"]["text"])
    assert torch.equal(a0["inputs"]["struct"], a1["inputs"]["struct"])

    ds_aug = MultimodalDataset("train", params=params, train=True, seed=params["seed"])
    b0 = ds_aug[0]
    b1 = ds_aug[0]
    assert b0["y"] == a0["y"] == b1["y"]
    assert b0["mask"] == a0["mask"] == b1["mask"]
    assert any(
        not torch.equal(ds_aug[i]["inputs"]["text"], ds_eval[i]["inputs"]["text"])
        for i in range(min(16, len(ds_aug)))
    )
    assert any(
        not torch.equal(ds_aug[i]["inputs"]["struct"], ds_eval[i]["inputs"]["struct"])
        for i in range(min(16, len(ds_aug)))
    )

    # Bruit sur years_experience borné à years_tolerance/2 (cohérence texte <-> structuré)
    years_tol = float(params["quality"]["years_tolerance"])
    years_std = float(ds_aug.std[0])
    diff_years = abs(float(b0["inputs"]["struct"][0] - a0["inputs"]["struct"][0])) * years_std
    assert diff_years <= 0.5 * years_tol + 1e-5

    l1 = get_dataloaders(params, batch_size=8, seed=123)
    l2 = get_dataloaders(params, batch_size=8, seed=123)
    batch1 = next(iter(l1["train"]))
    batch2 = next(iter(l2["train"]))
    assert torch.equal(batch1["inputs"]["text"], batch2["inputs"]["text"])
    assert torch.equal(batch1["inputs"]["struct"], batch2["inputs"]["struct"])
    assert torch.equal(batch1["y"], batch2["y"])
