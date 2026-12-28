"""Construit la modalité structurée (extraction depuis le texte + saisie déclarée) et la cible."""
import re

import numpy as np
import pandas as pd

from src.utils import get_logger, load_params, paths, set_seed, write_stats

YEARS = re.compile(r"(\d+)\s+years? of experience")


def extract_years(t):
    m = YEARS.search(t)
    return float(m.group(1)) if m else np.nan


def extract_degree(t):
    for key, deg in (("phd", "phd"), ("doctorate", "phd"), ("master", "master"),
                     ("bachelor", "bachelor"), ("licence", "bachelor")):
        if key in t:
            return deg
    return "none"


def skill_match(t, cat, skills):
    t_lower = str(t).lower()
    return sum(bool(re.search(rf"\b{re.escape(s.lower())}\b", t_lower)) for s in skills.get(cat, []))


def build(df, p):
    rng = np.random.default_rng(p["seed"])
    s = p["structured"]
    w = p["target"]
    out = pd.DataFrame({"candidate_id": df["candidate_id"], "category": df["category"],
                        "gender": df["gender"]})
    txt = df["text"].str.lower()
    out["years_from_text"] = txt.map(extract_years)
    out["years_experience"] = df["years_declared"].fillna(out["years_from_text"]).fillna(0.0)
    out["years_experience"] = out["years_experience"].clip(0, s["max_experience"])
    out["degree_level"] = df["degree_declared"].where(df["degree_declared"].notna(),
                                                      txt.map(extract_degree))
    out["test_score"] = df["test_score"]
    out["has_test"] = out["test_score"].notna().astype(int)
    out["skill_match"] = [skill_match(t, c, p["synthetic"]["skills"]) for t, c in zip(txt, df["category"])]
    deg_idx = out["degree_level"].map({d: i for i, d in enumerate(s["degrees"])})
    z = (w["w_years"] * out["years_experience"] + w["w_degree"] * deg_idx
         + w["w_test"] * (out["test_score"].fillna(65) - 65)
         + w["w_skill"] * (out["skill_match"] - 2.5) + w["bias"]
         + rng.normal(0, w["noise_std"], len(out)))
    out["score"] = 1 / (1 + np.exp(-z))
    out["label"] = (out["score"] >= w["threshold"]).astype(int)
    return out


if __name__ == "__main__":
    p = load_params()
    log = get_logger("build_structured")
    set_seed(p["seed"])
    P = paths(p)
    df = pd.read_csv(P["interim"] / "resumes_clean.csv")
    out = build(df, p)
    out.to_csv(P["interim"] / "structured.csv", index=False)
    log.info("%d lignes structurées, tests manquants=%.1f%%", len(out), 100 * (1 - out.has_test.mean()))
    write_stats(p, "build_structured", {"rows": len(out), "missing_test_rate": round(1 - out.has_test.mean(), 4),
                                        "positive_rate": round(out.label.mean(), 4)})
