"""Architecture modulaire multimodale (encodeurs, fusion, têtes et perte)."""
from src.models.multimodal import MultimodalModel, build_model, compute_loss

__all__ = ["MultimodalModel", "build_model", "compute_loss"]
