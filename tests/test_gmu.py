import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.fusion.gmu import GMU, FusionModel, loss_fn  # noqa: E402


def test_gmu_shapes():
    z, g = GMU(32)(torch.randn(4, 32), torch.randn(4, 32))
    assert z.shape == g.shape == (4, 32)
    assert ((g >= 0) & (g <= 1)).all()


def test_fusion_forward_and_missing_modality(splits):
    df = splits["train"].head(8)
    x_s = torch.tensor(df[["years_experience", "skill_match"]].to_numpy(np.float32))
    x_t = torch.randn(len(df), 64)
    mask = torch.tensor(df["has_test"].to_numpy(np.float32))
    m = FusionModel(64, 2, d=32)
    out = m(x_t, x_s, mask)
    assert out["logit"].shape == (len(df),) and out["gate"].shape == (len(df), 32)
    loss = loss_fn(out, torch.tensor(df["label"].to_numpy(np.float32)))
    loss.backward()
    assert torch.isfinite(loss)
