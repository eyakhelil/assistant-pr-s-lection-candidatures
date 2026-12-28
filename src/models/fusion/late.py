import torch.nn as nn


class LateFusion(nn.Module):
    """Fusion tardive : un logit par modalité, moyenne des logits disponibles (masque)."""
    outputs_logit = True

    def __init__(self, d, dropout):
        super().__init__()
        self.head_t, self.head_s = nn.Linear(d, 1), nn.Linear(d, 1)

    def forward(self, h_t, h_s, m_t, m_s):
        lt, ls = self.head_t(h_t).squeeze(-1), self.head_s(h_s).squeeze(-1)
        logit = (m_t * lt + m_s * ls) / (m_t + m_s).clamp(min=1.0)
        return logit, {}