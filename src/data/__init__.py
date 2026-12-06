"""Chargement et préparation des données multimodales (texte + structuré)."""
from src.data.dataset import MultimodalDataset, collate_fn, get_dataloaders

__all__ = ["MultimodalDataset", "collate_fn", "get_dataloaders"]
