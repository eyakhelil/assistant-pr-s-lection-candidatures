"""Prototype Partie B : fusion intermédiaire par unité à porte (GMU) texte + structuré.

h_T' = tanh(W_T h_T) ; h_S' = tanh(W_S h_S) ; g = sigmoid(W_g [h_T ; h_S]) ; z = g*h_T' + (1-g)*h_S'
"""
import torch
import torch.nn as nn


class GMU(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.wt, self.ws = nn.Linear(d, d), nn.Linear(d, d)
        self.wg = nn.Linear(2 * d, d)

    def forward(self, h_t, h_s):
        g = torch.sigmoid(self.wg(torch.cat([h_t, h_s], dim=-1)))
        z = g * torch.tanh(self.wt(h_t)) + (1 - g) * torch.tanh(self.ws(h_s))
        return z, g


class FusionModel(nn.Module):
    def __init__(self, d_text, d_struct, d=128, p_drop=0.1, p_modality_drop=0.2):
        super().__init__()
        self.proj_t = nn.Sequential(nn.Linear(d_text, d), nn.ReLU())
        self.mlp_s = nn.Sequential(nn.Linear(d_struct, 64), nn.ReLU(), nn.Linear(64, d), nn.ReLU())
        self.absent_s = nn.Parameter(torch.zeros(d))        # jeton « structuré absent » appris
        self.gmu = GMU(d)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(d, 1))
        self.aux_t, self.aux_s = nn.Linear(d, 1), nn.Linear(d, 1)   # pertes auxiliaires unimodales
        self.p_md = p_modality_drop

    def forward(self, x_text, x_struct, mask_struct=None):
        h_t, h_s = self.proj_t(x_text), self.mlp_s(x_struct)
        if mask_struct is None:
            mask_struct = torch.ones(x_text.size(0), device=x_text.device)
        if self.training:                                    # modality dropout
            drop = (torch.rand_like(mask_struct) < self.p_md).float()
            mask_struct = mask_struct * (1 - drop)
        m = mask_struct.unsqueeze(-1)
        h_s = m * h_s + (1 - m) * self.absent_s
        z, g = self.gmu(h_t, h_s)
        return {"logit": self.head(z).squeeze(-1), "gate": g,
                "aux_t": self.aux_t(h_t).squeeze(-1), "aux_s": self.aux_s(h_s).squeeze(-1)}


def loss_fn(out, y, lam=0.3):
    bce = nn.functional.binary_cross_entropy_with_logits
    return bce(out["logit"], y) + lam * (bce(out["aux_t"], y) + bce(out["aux_s"], y))
