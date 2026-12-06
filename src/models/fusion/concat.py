"""Fusion par concaténation des représentations latentes."""
import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """Concatène les vecteurs texte et structuré puis projette vers la dimension d."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        del dropout
        self.proj = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU())

    def forward(
        self, h: dict[str, torch.Tensor], mask: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        del mask
        z = self.proj(torch.cat([h["text"], h["struct"]], dim=-1))
        return {"z": z}
