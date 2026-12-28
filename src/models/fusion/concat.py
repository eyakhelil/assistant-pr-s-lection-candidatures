import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """Fusion intermédiaire naïve : z = ReLU(W [h_T ; h_S])."""
    outputs_logit = False

    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, h_t, h_s, m_t, m_s):
        return self.net(torch.cat([h_t, h_s], dim=-1)), {}