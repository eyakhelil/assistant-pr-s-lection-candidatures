"""Shared train/inference preprocessing for text embeddings and structured features."""
import re

import numpy as np
import pandas as pd
import torch

from src.data.dataset import CONT, STRUCT_COLS, struct_frame


def clean_text_str(t, lowercase=True):
    """Normalize whitespace and control characters identically to clean_text.py."""
    t = re.sub(r"[\x00-\x1f]+", " ", str(t))
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower() if lowercase else t


def fit_text_pipeline(p, train_texts):
    """Fit text encoder strictly on training texts."""
    e = p["embed"]
    if e["method"] == "minilm":
        return {"method": "minilm", "minilm_model": e["minilm_model"]}
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    tf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    xtr = tf.fit_transform(train_texts)
    svd = TruncatedSVD(min(e["dim"], xtr.shape[1] - 1), random_state=p["seed"]).fit(xtr)
    return {"method": "tfidf_svd", "tfidf": tf, "svd": svd}


def transform_text(texts, text_pipeline, p, apply_clean=False):
    """Transform raw or pre-cleaned texts into embedding vectors."""
    if apply_clean:
        lowercase = p["text"]["lowercase"]
        texts = [clean_text_str(t, lowercase) for t in texts]
    if text_pipeline["method"] == "minilm":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(text_pipeline["minilm_model"])
        return model.encode(list(texts), show_progress_bar=False).astype("float32")
    x = text_pipeline["tfidf"].transform(list(texts))
    return text_pipeline["svd"].transform(x).astype("float32")


def encode_inference_inputs(text, structured, text_pipeline, scaler, p):
    """Encode optional text and optional structured inputs into tensors + masks."""
    dim = int(p["embed"]["dim"])
    if text is not None and text.strip():
        raw_emb = transform_text([text], text_pipeline, p, apply_clean=True)
        norm_emb = ((raw_emb - scaler["emb_mean"]) / scaler["emb_std"]).astype(np.float32)
        t_tensor = torch.as_tensor(norm_emb)
        m_text = torch.ones(1, dtype=torch.float32)
    else:
        t_tensor = torch.zeros((1, dim), dtype=torch.float32)
        m_text = torch.zeros(1, dtype=torch.float32)

    if structured is not None:
        row = pd.DataFrame([{
            "years_experience": structured["years_experience"],
            "degree_level": structured["degree_level"],
            "test_score": structured.get("test_score"),
            "has_test": int(structured.get("test_score") is not None),
            "skill_match": structured["skill_match"],
        }])
        frame = struct_frame(row, p["structured"]["degrees"])
        for column in CONT:
            frame[column] = (frame[column] - scaler["mean"][column]) / scaler["std"][column]
        frame["test_score"] = frame["test_score"].fillna(0.0)
        s_tensor = torch.as_tensor(frame[STRUCT_COLS].to_numpy(dtype=np.float32))
        m_struct = torch.ones(1, dtype=torch.float32)
    else:
        s_tensor = torch.zeros((1, len(STRUCT_COLS)), dtype=torch.float32)
        m_struct = torch.zeros(1, dtype=torch.float32)

    return {"text": t_tensor, "structured": s_tensor}, {"text": m_text, "structured": m_struct}
