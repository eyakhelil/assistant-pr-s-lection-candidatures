"""Tests de l'architecture modulaire multimodale et unimodale."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
from src.data import get_dataloaders  # noqa: E402
from src.models import build_model, compute_loss  # noqa: E402


@pytest.fixture(scope="session")
def model_cfg():
    with open("configs/model.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def real_batch(params):
    """Charge un batch réel depuis data/processed ou ignore le test si absent."""
    d = Path(params["paths"]["processed"])
    needed = [f"{s}.csv" for s in ("train", "val", "test")] + [
        f"emb_{s}.npy" for s in ("train", "val", "test")
    ]
    if not all((d / name).exists() for name in needed):
        pytest.skip("lancer le pipeline avant les tests de modèles (make ci / dvc repro)")
    loaders = get_dataloaders(params, batch_size=8, seed=params["seed"])
    batch = next(iter(loaders["train"]))
    d_text = int(np.load(d / "emb_train.npy").shape[1])
    return batch, d_text


@pytest.mark.parametrize("fusion_name", ["concat", "late", "gmu"])
def test_forward_shapes_all_fusions(model_cfg, real_batch, fusion_name):
    batch, d_text = real_batch
    cfg = deepcopy(model_cfg)
    cfg["fusion"]["name"] = fusion_name
    d = int(cfg["d"])
    bs = batch["y"].shape[0]

    model = build_model(cfg, d_text=d_text, d_struct=batch["inputs"]["struct"].shape[1])
    model.eval()
    out = model(batch["inputs"], batch["mask"])

    assert out["logit"].shape == (bs,)
    assert out["aux_text"].shape == (bs,)
    assert out["aux_struct"].shape == (bs,)
    if fusion_name == "gmu":
        assert out["gate"] is not None
        assert out["gate"].shape == (bs, d)
        assert ((out["gate"] >= 0.0) & (out["gate"] <= 1.0)).all()
    else:
        assert out["gate"] is None


@pytest.mark.parametrize("modality", ["text", "struct"])
def test_unimodal_configs(model_cfg, real_batch, modality):
    batch, d_text = real_batch
    cfg = deepcopy(model_cfg)
    cfg["modalities"] = [modality]
    bs = batch["y"].shape[0]

    model = build_model(cfg, d_text=d_text, d_struct=batch["inputs"]["struct"].shape[1])
    out = model(batch["inputs"], batch["mask"])

    assert out["logit"].shape == (bs,)
    assert out["aux_text"] is None
    assert out["aux_struct"] is None
    assert out["gate"] is None
    loss = compute_loss(out, batch["y"], cfg)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("fusion_name", ["concat", "late", "gmu"])
@pytest.mark.parametrize("missing_mod", ["text", "struct"])
def test_missing_modality_forward(model_cfg, real_batch, fusion_name, missing_mod):
    batch, d_text = real_batch
    cfg = deepcopy(model_cfg)
    cfg["fusion"]["name"] = fusion_name
    bs = batch["y"].shape[0]

    inputs = {k: v.clone() for k, v in batch["inputs"].items()}
    mask = {k: v.clone() for k, v in batch["mask"].items()}
    inputs[missing_mod].zero_()
    mask[missing_mod].zero_()

    model = build_model(cfg, d_text=d_text, d_struct=inputs["struct"].shape[1])
    out = model(inputs, mask)

    assert out["logit"].shape == (bs,)
    assert torch.isfinite(out["logit"]).all()
    loss = compute_loss(out, batch["y"], cfg)
    assert torch.isfinite(loss)


def test_modality_dropout_never_drops_both(model_cfg, real_batch):
    batch, d_text = real_batch
    cfg = deepcopy(model_cfg)
    cfg["modality_dropout"] = 0.99
    model = build_model(cfg, d_text=d_text, d_struct=batch["inputs"]["struct"].shape[1])
    model.train()

    ones = torch.ones_like(batch["mask"]["text"])
    eff = model._apply_modality_dropout({"text": ones, "struct": ones})
    assert ((eff["text"] + eff["struct"]) >= 1.0).all()

    model.eval()
    eff_eval = model._apply_modality_dropout({"text": ones, "struct": ones})
    assert torch.equal(eff_eval["text"], ones)
    assert torch.equal(eff_eval["struct"], ones)


def test_overfit_small_batch(model_cfg, real_batch):
    batch, d_text = real_batch
    cfg = deepcopy(model_cfg)
    cfg["fusion"]["dropout"] = 0.0
    cfg["modality_dropout"] = 0.0

    torch.manual_seed(0)
    model = build_model(cfg, d_text=d_text, d_struct=batch["inputs"]["struct"].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    losses = []
    model.train()
    for _ in range(80):
        opt.zero_grad()
        out = model(batch["inputs"], batch["mask"])
        loss = compute_loss(out, batch["y"], cfg)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    main_loss = float(torch.nn.functional.binary_cross_entropy_with_logits(out["logit"], batch["y"]))
    assert main_loss < 0.01
    assert losses[-1] < 0.1
    assert losses[-1] < losses[0] * 0.1


def test_cpu_reproducibility_same_seed(model_cfg, real_batch):
    batch, d_text = real_batch
    cfg = deepcopy(model_cfg)
    d_struct = batch["inputs"]["struct"].shape[1]

    def run_once():
        torch.manual_seed(42)
        model = build_model(cfg, d_text=d_text, d_struct=d_struct)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"],
        )
        model.train()
        last_loss = None
        for _ in range(5):
            opt.zero_grad()
            out = model(batch["inputs"], batch["mask"])
            loss = compute_loss(out, batch["y"], cfg)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        return last_loss

    assert run_once() == pytest.approx(run_once(), rel=0.0, abs=1e-7)
