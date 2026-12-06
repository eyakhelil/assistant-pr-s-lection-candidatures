"""Fusion intermédiaire par Gated Multimodal Unit (GMU)."""
import torch
import torch.nn as nn

from src.fusion.gmu import GMU


class GMUFusion(nn.Module):
    """Adapte la classe prototype GMU à l'interface unifiée forward(h, mask)."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        del dropout
        self.gmu = GMU(d)

    def forward(
        self, h: dict[str, torch.Tensor], mask: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        del mask
        z, g = self.gmu(h["text"], h["struct"])
        return {"z": z, "gate": g}
