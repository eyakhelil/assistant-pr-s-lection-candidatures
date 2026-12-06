"""Découpage train/val/test par candidate_id (un candidat n'apparaît que dans un seul ensemble)."""
import numpy as np
import pandas as pd

from src.utils import get_logger, load_params, paths, set_seed, write_stats

if __name__ == "__main__":
    p = load_params()
    log = get_logger("split")
    set_seed(p["seed"])
    P = paths(p)
    sp = p["split"]
    df = pd.read_csv(P["interim"] / "aligned.csv")
    ids = np.random.default_rng(p["seed"]).permutation(df["candidate_id"].unique())
    n_tr, n_va = int(len(ids) * sp["train"]), int(len(ids) * sp["val"])
    groups = {"train": ids[:n_tr], "val": ids[n_tr:n_tr + n_va], "test": ids[n_tr + n_va:]}
    P["processed"].mkdir(parents=True, exist_ok=True)
    parts = {k: df[df["candidate_id"].isin(v)].reset_index(drop=True) for k, v in groups.items()}
    if sp["inject_leak"]:      # ÉCHEC CONTRÔLÉ pour la démo
        log.warning("inject_leak=true : un candidat du train est copié dans le test")
        parts["test"] = pd.concat([parts["test"], parts["train"].head(1)], ignore_index=True)
    for k, v in parts.items():
        v.to_csv(P["processed"] / f"{k}.csv", index=False)
    write_stats(p, "split", {k: len(v) for k, v in parts.items()})
    log.info({k: len(v) for k, v in parts.items()})
