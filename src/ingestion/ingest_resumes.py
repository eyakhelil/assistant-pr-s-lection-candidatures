"""Ingestion : unifie CV synthétiques (+ Kaggle Resume Dataset si activé)."""
import numpy as np
import pandas as pd

from src.utils import get_logger, load_params, paths, set_seed, write_stats

COLS = ["candidate_id", "text", "category", "source", "years_declared", "degree_declared",
        "test_score", "gender"]


def load_synthetic(raw):
    df = pd.read_csv(raw / "synthetic" / "synthetic_resumes.csv")
    df["source"] = "synthetic"
    return df


def load_kaggle(raw, filename):
    k = pd.read_csv(raw / "kaggle" / filename)
    df = pd.DataFrame({"candidate_id": "kg_" + k["ID"].astype(str), "text": k["Resume_str"],
                       "category": k["Category"].str.lower(), "source": "kaggle"})
    for c in ["years_declared", "degree_declared", "test_score"]:
        df[c] = np.nan
    df["gender"] = "unknown"
    return df


if __name__ == "__main__":
    p = load_params()
    log = get_logger("ingest")
    set_seed(p["seed"])
    P = paths(p)
    frames = [load_synthetic(P["raw"])]
    if p["sources"]["use_kaggle"]:
        frames.append(load_kaggle(P["raw"], p["sources"]["kaggle_file"]))
    df = pd.concat(frames, ignore_index=True)[COLS]
    P["interim"].mkdir(parents=True, exist_ok=True)
    df.to_csv(P["interim"] / "resumes_raw.csv", index=False)
    log.info("%d CV ingérés", len(df))
    write_stats(p, "ingest", {"rows": len(df), "by_source": df["source"].value_counts().to_dict()})
