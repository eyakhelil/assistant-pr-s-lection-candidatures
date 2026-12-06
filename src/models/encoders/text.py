"""Encodeur MLP pour les embeddings texte figés."""
import torch.nn as nn


class TextMLPEncoder(nn.Module):
    """Projette un embedding texte de dimension d_text vers l'espace latent de dimension d."""

    def __init__(self, d_text, d, dropout=0.0):
        super().__init__()
        layers = [
            nn.Linear(d_text, d),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([nn.Linear(d, d), nn.ReLU()])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
