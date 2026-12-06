"""Encodeur MLP pour les variables tabulaires structurées."""
import torch.nn as nn


class StructMLPEncoder(nn.Module):
    """Projette les variables structurées (dimension d_struct) vers l'espace latent d."""

    def __init__(self, d_struct, d, hidden_dim=64, dropout=0.0):
        super().__init__()
        layers = [
            nn.Linear(d_struct, hidden_dim),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([nn.Linear(hidden_dim, d), nn.ReLU()])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
