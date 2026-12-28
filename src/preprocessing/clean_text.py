"""Nettoyage du texte, filtrage des CV trop courts/longs, dédoublonnage par hash."""
import re

import pandas as pd

from src.utils import get_logger, load_params, paths, set_seed, write_stats
from src.validation.checks import text_hash


def clean(t, lowercase):
    t = re.sub(r"[\x00-\x1f]+", " ", str(t))
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower() if lowercase else t


if __name__ == "__main__":
    p = load_params()
    log = get_logger("clean")
    set_seed(p["seed"])
    P = paths(p)
    t = p["text"]
    df = pd.read_csv(P["interim"] / "resumes_raw.csv")
    n0 = len(df)
    df["text"] = df["text"].map(lambda x: clean(x, t["lowercase"]))
    df = df[df["text"].str.len().between(t["min_chars"], t["max_chars"])]
    n_len = n0 - len(df)
    df = df.assign(h=df["text"].map(text_hash)).drop_duplicates("h").drop(columns="h")
    n_dup = n0 - n_len - len(df)
    df.to_csv(P["interim"] / "resumes_clean.csv", index=False)
    log.info("in=%d out=%d (trop court/long=%d, doublons=%d)", n0, len(df), n_len, n_dup)
    write_stats(p, "clean", {"rows_in": n0, "rows_out": len(df), "rejected_length": n_len,
                             "rejected_duplicates": n_dup, "reject_rate": round(1 - len(df) / n0, 4)})
