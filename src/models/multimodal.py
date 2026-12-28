"""Assemble encodeurs + fusion + tête à partir de la configuration (configs/model.yaml)."""
import torch
import torch.nn as nn

from src.models.encoders.mlp import MLPEncoder
from src.models.fusion import FUSIONS
from src.models.heads.classifier import ClassifierHead


class MultimodalModel(nn.Module):
    def __init__(self, cfg, d_text, d_struct):
        super().__init__()
        d, h, dr = cfg["d"], cfg["hidden"], cfg["dropout"]
        mods = cfg["modalities"]
        self.use_t, self.use_s = "text" in mods, "structured" in mods
        self.both = self.use_t and self.use_s
        self.p_md = cfg["modality_dropout"]
        if self.use_t:
            self.enc_t = MLPEncoder(d_text, d, h, dr)
            self.absent_t = nn.Parameter(torch.zeros(d))      # jeton « texte absent » appris
        if self.use_s:
            self.enc_s = MLPEncoder(d_struct, d, h, dr)
            self.absent_s = nn.Parameter(torch.zeros(d))      # jeton « structuré absent » appris
        if self.both and cfg["fusion"] == "gmu":
            self.fusion = FUSIONS[cfg["fusion"]](d, dr, use_gate=not cfg.get("disable_gate", False))
        else:
            self.fusion = FUSIONS[cfg["fusion"]](d, dr) if self.both else None
        if not (self.both and self.fusion.outputs_logit):
            self.head = ClassifierHead(d, dr)
        if self.both and cfg["aux_loss_weight"] > 0:           # têtes auxiliaires unimodales
            self.aux_t, self.aux_s = nn.Linear(d, 1), nn.Linear(d, 1)

    @staticmethod
    def _fill(h, m, absent):
        m = m.unsqueeze(-1)
        return m * h + (1 - m) * absent

    def forward(self, inputs, mask, force_absent=()):
        """force_absent : modalités à traiter comme absentes (test de masquage)."""
        gate = aux_t = aux_s = None
        m = {k: (torch.zeros_like(v) if k in force_absent else v.float()) for k, v in mask.items()}
        if self.both:
            mt, ms = m["text"], m["structured"]
            if self.training and self.p_md > 0:                # modality dropout (jamais les deux)
                r = torch.rand_like(mt)
                mt = mt * (r >= self.p_md / 2).float()
                ms = ms * ((r < self.p_md / 2) | (r >= self.p_md)).float()
            h_t = self._fill(self.enc_t(inputs["text"]), mt, self.absent_t)
            h_s = self._fill(self.enc_s(inputs["structured"]), ms, self.absent_s)
            z, info = self.fusion(h_t, h_s, mt, ms)
            logit = z if self.fusion.outputs_logit else self.head(z).squeeze(-1)
            gate = info.get("gate")
            if hasattr(self, "aux_t"):
                aux_t, aux_s = self.aux_t(h_t).squeeze(-1), self.aux_s(h_s).squeeze(-1)
        elif self.use_t:
            h = self._fill(self.enc_t(inputs["text"]), m["text"], self.absent_t)
            logit = self.head(h).squeeze(-1)
        else:
            h = self._fill(self.enc_s(inputs["structured"]), m["structured"], self.absent_s)
            logit = self.head(h).squeeze(-1)
        return {"logit": logit, "gate": gate, "aux_t": aux_t, "aux_s": aux_s}
