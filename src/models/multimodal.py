"""Assemblage modulaire des modèles multimodaux et unimodaux + fonction de perte.

Écarts volontaires par rapport au prototype `src/fusion/gmu.py` (pour le rapport) :
1. Sens et généralisation du masque :
   - Dans `src/fusion/gmu.py`, seul `mask_struct` (optionnel) était géré, avec un seul
     jeton appris `absent_s` (`text` était supposé toujours présent).
   - Ici, `mask` est un dictionnaire par modalité `{"text": (B,), "struct": (B,)}` où
     `1.0` signifie modalité présente et `0.0` modalité absente (convention opposée au
     `key_padding_mask` booléen de PyTorch où `True` = ignoré). Les deux modalités
     disposent d'un jeton appris `absent_tokens[mod]`.
2. Modality dropout symétrique et mutuellement exclusif :
   - Dans `src/fusion/gmu.py`, le modality dropout ne pouvait masquer que `struct`.
   - Ici, en mode `train()` uniquement et en multimodal, il masque au plus UNE modalité
     par échantillon (jamais `text` et `struct` en même temps) et n'est pas appliqué si
     l'une des modalités est déjà absente (`mask == 0`).
3. Moment du calcul des pertes auxiliaires :
   - Dans `src/fusion/gmu.py`, `aux_s` était calculé après remplacement par `absent_s`
     (incluant le modality dropout).
   - Ici, `aux_text` et `aux_struct` sont calculés sur la représentation encodeur avant
     modality dropout (après substitution éventuelle des modalités réellement absentes),
     afin que chaque encodeur continue de recevoir un gradient unimodal propre même
     lorsque sa branche est coupée côté fusion.
4. Encodeurs et interface :
   - `TextMLPEncoder` remplace la projection linéaire unique `proj_t`, et la sortie
     utilise les clés `aux_text` / `aux_struct` (au lieu de `aux_t` / `aux_s`) et
     `gate=None` lorsque la fusion choisie (`concat`, `late`) ou le mode unimodal n'a
     pas de porte.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoders import build_struct_encoder, build_text_encoder
from src.models.fusion import build_fusion
from src.models.heads import BinaryHead

SUPPORTED_MODALITIES = ("text", "struct")


class MultimodalModel(nn.Module):
    """Modèle unifié gérant les configurations multimodales (concat/late/gmu) et unimodales."""

    def __init__(self, modalities, encoders, absent_tokens, fusion=None, head=None, aux_heads=None,
                 modality_dropout=0.0):
        super().__init__()
        self.modalities = list(modalities)
        self.encoders = encoders
        self.absent_tokens = absent_tokens
        self.fusion = fusion
        self.head = head
        self.aux_heads = aux_heads
        self.modality_dropout = float(modality_dropout)

    def _apply_modality_dropout(self, mask):
        """Masque aléatoirement au plus une modalité par échantillon en mode train uniquement."""
        if not self.training or self.modality_dropout <= 0.0 or len(self.modalities) < 2:
            return mask
        m_t = mask["text"]
        m_s = mask["struct"]
        both_present = (m_t > 0.5) & (m_s > 0.5)
        drop_event = (torch.rand_like(m_t) < self.modality_dropout) & both_present
        drop_text = (torch.rand_like(m_t) < 0.5) & drop_event
        drop_struct = drop_event & (~drop_text)
        return {
            "text": m_t * (~drop_text).to(m_t.dtype),
            "struct": m_s * (~drop_struct).to(m_s.dtype),
        }

    def forward(self, inputs, mask=None):
        """Passe avant retournant {"logit", "aux_text", "aux_struct", "gate"}."""
        ref = inputs[self.modalities[0]]
        batch_size = ref.size(0)
        device = ref.device

        # Convention : 1.0 = modalité présente, 0.0 = modalité absente (remplacée par absent_token).
        orig_mask = {}
        h_present = {}
        for mod in self.modalities:
            h_enc = self.encoders[mod](inputs[mod])
            if mask is not None and mod in mask:
                m = mask[mod].to(dtype=h_enc.dtype, device=device)
            else:
                m = torch.ones(batch_size, dtype=h_enc.dtype, device=device)
            orig_mask[mod] = m
            m_col = m.unsqueeze(-1)
            h_present[mod] = m_col * h_enc + (1.0 - m_col) * self.absent_tokens[mod]

        # Mode unimodal : pas de fusion ni de perte auxiliaire redondante.
        if len(self.modalities) == 1:
            mod = self.modalities[0]
            return {
                "logit": self.head(h_present[mod]),
                "aux_text": None,
                "aux_struct": None,
                "gate": None,
            }

        aux_text = self.aux_heads["text"](h_present["text"]).squeeze(-1)
        aux_struct = self.aux_heads["struct"](h_present["struct"]).squeeze(-1)

        eff_mask = self._apply_modality_dropout(orig_mask)
        h_fusion = {}
        for mod in self.modalities:
            m_col = eff_mask[mod].unsqueeze(-1)
            h_fusion[mod] = m_col * h_present[mod] + (1.0 - m_col) * self.absent_tokens[mod]

        fusion_out = self.fusion(h_fusion, eff_mask)
        logit = fusion_out["logit"] if "logit" in fusion_out else self.head(fusion_out["z"])
        return {
            "logit": logit,
            "aux_text": aux_text,
            "aux_struct": aux_struct,
            "gate": fusion_out.get("gate"),
        }


def build_model(cfg, d_text, d_struct=5):
    """Assemble encodeurs, fusion et tête à partir d'un dictionnaire de configuration."""
    modalities = list(cfg.get("modalities", SUPPORTED_MODALITIES))
    if not modalities or any(m not in SUPPORTED_MODALITIES for m in modalities):
        raise ValueError(f"Modalités invalides : {modalities} ; attendues dans {SUPPORTED_MODALITIES}")
    if len(set(modalities)) != len(modalities):
        raise ValueError(f"Modalités dupliquées : {modalities}")

    d = int(cfg["d"])
    enc_cfg = cfg.get("encoders", {})
    fusion_cfg = dict(cfg.get("fusion", {}))
    fusion_name = fusion_cfg.pop("name", "gmu")
    head_dropout = float(fusion_cfg.get("dropout", 0.1))

    encoders = nn.ModuleDict()
    absent_tokens = nn.ParameterDict()
    for mod in modalities:
        if mod == "text":
            encoders[mod] = build_text_encoder(enc_cfg.get("text", "mlp"), d_text=d_text, d=d)
        else:
            encoders[mod] = build_struct_encoder(enc_cfg.get("struct", "mlp"), d_struct=d_struct, d=d)
        absent_tokens[mod] = nn.Parameter(torch.zeros(d))

    if len(modalities) == 1:
        return MultimodalModel(
            modalities=modalities,
            encoders=encoders,
            absent_tokens=absent_tokens,
            fusion=None,
            head=BinaryHead(d, dropout=head_dropout),
            aux_heads=None,
            modality_dropout=0.0,
        )

    fusion = build_fusion(fusion_name, d=d, **fusion_cfg)
    head = None if fusion_name == "late" else BinaryHead(d, dropout=head_dropout)
    aux_heads = nn.ModuleDict({mod: nn.Linear(d, 1) for mod in modalities})
    return MultimodalModel(
        modalities=modalities,
        encoders=encoders,
        absent_tokens=absent_tokens,
        fusion=fusion,
        head=head,
        aux_heads=aux_heads,
        modality_dropout=float(cfg.get("modality_dropout", 0.0)),
    )


def compute_loss(out, y, cfg=None):
    """Calcule BCE(logit) + aux_loss_weight * (BCE(aux_text) + BCE(aux_struct)) avec pos_weight optionnel."""
    cfg = cfg or {}
    target = y.to(dtype=out["logit"].dtype, device=out["logit"].device)

    pw = cfg.get("pos_weight")
    if pw is None:
        pw = cfg.get("train", {}).get("pos_weight")
    pos_weight = torch.tensor(float(pw), dtype=target.dtype, device=target.device) if pw is not None else None

    loss = F.binary_cross_entropy_with_logits(out["logit"], target, pos_weight=pos_weight)
    aux_w = float(cfg.get("aux_loss_weight", 0.0))
    if aux_w > 0.0:
        for key in ("aux_text", "aux_struct"):
            if out.get(key) is not None:
                loss = loss + aux_w * F.binary_cross_entropy_with_logits(
                    out[key], target, pos_weight=pos_weight
                )
    return loss
