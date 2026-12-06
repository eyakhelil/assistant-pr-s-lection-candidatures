"""Baselines (texte seul, structuré seul, concaténation, fusion tardive) + suivi MLflow."""
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.utils import get_logger, load_params, paths, set_seed, write_stats

STRUCT = ["years_experience", "degree_idx", "test_filled", "has_test", "skill_match"]


def struct_features(df, degrees):
    x = df.copy()
    x["degree_idx"] = x["degree_level"].map({d: i for i, d in enumerate(degrees)})
    x["test_filled"] = x["test_score"].fillna(65)
    return x[STRUCT].to_numpy(float)


if __name__ == "__main__":
    p = load_params()
    log = get_logger("baselines")
    set_seed(p["seed"])
    P = paths(p)
    sp = {k: pd.read_csv(P["processed"] / f"{k}.csv") for k in ("train", "test")}
    emb = {k: np.load(P["processed"] / f"emb_{k}.npy") for k in sp}
    S = {k: struct_features(v, p["structured"]["degrees"]) for k, v in sp.items()}
    y = {k: v["label"].to_numpy() for k, v in sp.items()}
    models = {"text_only": (emb, LogisticRegression(max_iter=1000)),
              "struct_only": (S, GradientBoostingClassifier(random_state=p["seed"])),
              "concat": ({k: np.hstack([emb[k], S[k]]) for k in sp},
                         GradientBoostingClassifier(random_state=p["seed"]))}
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    proba, res = {}, {}
    for name, (X, m) in models.items():
        with mlflow.start_run(run_name=name):
            m.fit(X["train"], y["train"])
            proba[name] = m.predict_proba(X["test"])[:, 1]
            res[name] = float(roc_auc_score(y["test"], proba[name]))
            mlflow.log_metric("auc_test", res[name])
            mlflow.log_params({"model": name, "seed": p["seed"]})
    late = (proba["text_only"] + proba["struct_only"]) / 2
    res["late_fusion"] = float(roc_auc_score(y["test"], late))
    with mlflow.start_run(run_name="late_fusion"):
        mlflow.log_metric("auc_test", res["late_fusion"])
    write_stats(p, "baselines", res)
    log.info(res)
