"""Embeddings du texte, mis en cache (fit uniquement sur train => pas de fuite)."""
import numpy as np
import pandas as pd

from src.preprocessing.inference_prep import fit_text_pipeline, transform_text
from src.utils import get_logger, load_params, paths, set_seed, write_stats

if __name__ == "__main__":
    p = load_params()
    log = get_logger("embed")
    set_seed(p["seed"])
    P = paths(p)
    e = p["embed"]
    sp = {k: pd.read_csv(P["processed"] / f"{k}.csv") for k in ("train", "val", "test")}
    text_pipeline = fit_text_pipeline(p, sp["train"]["text"].tolist())
    enc = {k: transform_text(v["text"].tolist(), text_pipeline, p, apply_clean=False) for k, v in sp.items()}
    for k, v in enc.items():
        np.save(P["processed"] / f"emb_{k}.npy", v.astype("float32"))
    write_stats(p, "embed", {"method": e["method"], "shape_train": list(enc["train"].shape)})
    log.info("embeddings : %s", enc["train"].shape)
