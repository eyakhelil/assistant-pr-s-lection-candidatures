import torch
import torch.nn as nn


class GMUFusion(nn.Module):
    """Gated Multimodal Unit (Arevalo et al., 2017).

    h_T' = tanh(W_T h_T) ; h_S' = tanh(W_S h_S)
    g = sigmoid(W_g [h_T ; h_S]) ; z = g * h_T' + (1 - g) * h_S'
    """
    outputs_logit = False

    def __init__(self, d, dropout, use_gate=True):
        super().__init__()
        self.wt, self.ws = nn.Linear(d, d), nn.Linear(d, d)
        self.use_gate = use_gate
        if use_gate:
            self.wg = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_t, h_s, m_t, m_s):
        g = (torch.sigmoid(self.wg(torch.cat([h_t, h_s], dim=-1))) if self.use_gate
             else torch.full_like(h_t, 0.5))
        z = g * torch.tanh(self.wt(h_t)) + (1 - g) * torch.tanh(self.ws(h_s))
        return self.drop(z), {"gate": g if self.use_gate else None}
