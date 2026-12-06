"""Registre et constructeur des stratégies de fusion multimodale."""
from src.models.fusion.concat import ConcatFusion
from src.models.fusion.gmu_fusion import GMUFusion
from src.models.fusion.late import LateFusion

FUSION_REGISTRY = {
    "concat": ConcatFusion,
    "late": LateFusion,
    "gmu": GMUFusion,
}


def build_fusion(name, d, **kwargs):
    """Instancie un module de fusion enregistré dans FUSION_REGISTRY."""
    if name not in FUSION_REGISTRY:
        raise ValueError(f"Fusion inconnue '{name}' ; choix : {list(FUSION_REGISTRY)}")
    return FUSION_REGISTRY[name](d=d, **kwargs)


__all__ = ["FUSION_REGISTRY", "ConcatFusion", "LateFusion", "GMUFusion", "build_fusion"]
