"""Fusion tardive (combinaison des logits unimodaux)."""
import torch
import torch.nn as nn


class LateFusion(nn.Module):
    """Calcule un logit par modalité puis moyenne selon les masques de présence."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.heads = nn.ModuleDict({
            "text": nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1)),
            "struct": nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1)),
        })

    def forward(
        self, h: dict[str, torch.Tensor], mask: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        logit_t = self.heads["text"](h["text"]).squeeze(-1)
        logit_s = self.heads["struct"](h["struct"]).squeeze(-1)
        m_t = mask["text"].to(dtype=logit_t.dtype, device=logit_t.device)
        m_s = mask["struct"].to(dtype=logit_s.dtype, device=logit_s.device)
        denom = m_t + m_s
        weighted = m_t * logit_t + m_s * logit_s
        logit = torch.where(denom > 0, weighted / denom.clamp(min=1.0), 0.5 * (logit_t + logit_s))
        return {"logit": logit}
