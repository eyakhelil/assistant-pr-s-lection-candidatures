"""Embeddings du texte, mis en cache (fit uniquement sur train => pas de fuite)."""
import numpy as np
import pandas as pd

from src.utils import get_logger, load_params, paths, set_seed, write_stats

if __name__ == "__main__":
    p = load_params()
    log = get_logger("embed")
    set_seed(p["seed"])
    P = paths(p)
    e = p["embed"]
    sp = {k: pd.read_csv(P["processed"] / f"{k}.csv") for k in ("train", "val", "test")}
    if e["method"] == "minilm":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(e["minilm_model"])
        enc = {k: m.encode(v["text"].tolist(), show_progress_bar=False) for k, v in sp.items()}
    else:
        import joblib
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import Pipeline

        tf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
        xtr = tf.fit_transform(sp["train"]["text"])
        svd = TruncatedSVD(min(e["dim"], xtr.shape[1] - 1), random_state=p["seed"]).fit(xtr)
        # Regroupe vectorisation TF-IDF et SVD (ajustés sur train uniquement) pour réutilisation.
        pipe = Pipeline([("tfidf", tf), ("svd", svd)])
        enc = {k: pipe.transform(v["text"]) for k, v in sp.items()}
        joblib.dump(pipe, P["processed"] / "text_pipeline.joblib")
    for k, v in enc.items():
        np.save(P["processed"] / f"emb_{k}.npy", v.astype("float32"))
    write_stats(p, "embed", {"method": e["method"], "shape_train": list(enc["train"].shape)})
    log.info("embeddings : %s", enc["train"].shape)
