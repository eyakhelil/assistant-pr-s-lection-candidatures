import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.engine import compute_loss  # noqa: E402
from src.models.fusion.gmu import GMUFusion  # noqa: E402
from src.models.multimodal import MultimodalModel  # noqa: E402


def test_gmu_shapes():
    z, info = GMUFusion(32, dropout=0.0)(
        torch.randn(4, 32), torch.randn(4, 32), torch.ones(4), torch.ones(4)
    )
    g = info["gate"]
    assert z.shape == g.shape == (4, 32)
    assert ((g >= 0) & (g <= 1)).all()


def test_fusion_forward_and_missing_modality(splits):
    df = splits["train"].head(8)
    x_s = torch.tensor(df[["years_experience", "skill_match"]].to_numpy(np.float32))
    x_t = torch.randn(len(df), 64)
    mask_s = torch.tensor(df["has_test"].to_numpy(np.float32))
    mask_t = torch.ones(len(df), dtype=torch.float32)
    cfg = {
        "d": 32,
        "hidden": 16,
        "dropout": 0.0,
        "modalities": ["text", "structured"],
        "fusion": "gmu",
        "modality_dropout": 0.0,
        "aux_loss_weight": 0.3,
    }
    m = MultimodalModel(cfg, 64, 2)
    out = m({"text": x_t, "structured": x_s}, {"text": mask_t, "structured": mask_s})
    assert out["logit"].shape == (len(df),) and out["gate"].shape == (len(df), 32)
    loss = compute_loss(out, torch.tensor(df["label"].to_numpy(np.float32)), cfg, pos_weight=torch.tensor(1.0))
    loss.backward()
    assert torch.isfinite(loss)
