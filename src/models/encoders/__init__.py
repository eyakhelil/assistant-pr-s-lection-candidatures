"""Registre et constructeurs des encodeurs unimodaux."""
from src.models.encoders.struct import StructMLPEncoder
from src.models.encoders.text import TextMLPEncoder

TEXT_ENCODERS = {"mlp": TextMLPEncoder}
STRUCT_ENCODERS = {"mlp": StructMLPEncoder}


def _parse_cfg(spec):
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, dict):
        cfg = dict(spec)
        name = cfg.pop("name", "mlp")
        return name, cfg
    raise ValueError(f"Configuration d'encodeur invalide : {spec}")


def build_text_encoder(spec, d_text, d):
    """Construit l'encodeur texte à partir de son nom ou dict de configuration."""
    name, kwargs = _parse_cfg(spec)
    if name not in TEXT_ENCODERS:
        raise ValueError(f"Encodeur texte inconnu '{name}' ; choix : {list(TEXT_ENCODERS)}")
    return TEXT_ENCODERS[name](d_text=d_text, d=d, **kwargs)


def build_struct_encoder(spec, d_struct, d):
    """Construit l'encodeur structuré à partir de son nom ou dict de configuration."""
    name, kwargs = _parse_cfg(spec)
    if name not in STRUCT_ENCODERS:
        raise ValueError(f"Encodeur structuré inconnu '{name}' ; choix : {list(STRUCT_ENCODERS)}")
    return STRUCT_ENCODERS[name](d_struct=d_struct, d=d, **kwargs)


__all__ = [
    "TEXT_ENCODERS",
    "STRUCT_ENCODERS",
    "TextMLPEncoder",
    "StructMLPEncoder",
    "build_text_encoder",
    "build_struct_encoder",
]
