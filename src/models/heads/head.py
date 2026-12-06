"""Tête de classification binaire produisant un logit scalaire."""
import torch.nn as nn


class BinaryHead(nn.Module):
    """Classifieur binaire linéaire avec dropout optionnel retournant un tenseur (B,)."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)
