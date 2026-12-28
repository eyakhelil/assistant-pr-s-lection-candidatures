"""Génération de CV synthétiques anonymisés (aucune donnée personnelle réelle)."""
import numpy as np
import pandas as pd

from src.utils import get_logger, load_params, paths, set_seed, write_stats

DEG_PHRASE = {"none": "high school diploma", "bachelor": "bachelor degree",
              "master": "master degree", "phd": "phd doctorate"}
FILLERS = [
    "Strong team player with excellent communication and problem solving abilities.",
    "Led several projects from planning to delivery while respecting deadlines and budgets.",
    "Comfortable working in international and multicultural environments.",
    "Passionate about continuous learning and sharing knowledge with colleagues.",
    "Recognized for rigor, autonomy and attention to detail in every assignment.",
]


def generate(p):
    s = p["synthetic"]
    rng = np.random.default_rng(p["seed"])
    skills = s["skills"]
    cats = list(skills)
    degrees = p["structured"]["degrees"]
    rows = []
    for i in range(s["n_candidates"]):
        cat = str(rng.choice(cats))
        years = int(np.clip(rng.normal(6, 5), 0, 40))
        deg = str(rng.choice(degrees, p=[0.15, 0.45, 0.30, 0.10]))
        test = float(np.clip(rng.normal(65, 15), 0, 100))
        if rng.random() < s["missing_test_rate"]:
            test = np.nan
        n_rel = int(rng.integers(0, 6))
        rel = list(rng.choice(skills[cat], size=n_rel, replace=False))
        other = [str(x) for c in cats if c != cat for x in rng.choice(skills[c], 1)][:2]
        sk = [str(x) for x in rel] + other
        rng.shuffle(sk)
        parts = [f"Professional profile: {cat.replace('_', ' ')} specialist."]
        if rng.random() < s["mention_years_rate"]:
            parts.append(f"{years} years of experience in the field.")
        parts.append(f"Education: {DEG_PHRASE[deg]}.")
        parts.append("Key skills: " + ", ".join(sk) + ".")
        parts += [str(x) for x in rng.choice(FILLERS, 3, replace=False)]
        rows.append({"candidate_id": f"syn_{i:05d}", "text": " ".join(parts), "category": cat,
                     "years_declared": years, "degree_declared": deg, "test_score": test,
                     "gender": str(rng.choice(["F", "M"]))})
    df = pd.DataFrame(rows)
    n_dup = int(len(df) * s["duplicate_rate"])
    dup = df.sample(n_dup, random_state=p["seed"]).copy()
    dup["candidate_id"] = [f"syn_dup{i:04d}" for i in range(n_dup)]
    return pd.concat([df, dup], ignore_index=True)


if __name__ == "__main__":
    p = load_params()
    log = get_logger("generate")
    set_seed(p["seed"])
    df = generate(p)
    out = paths(p)["raw"] / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "synthetic_resumes.csv", index=False)
    log.info("%d CV synthétiques générés", len(df))
    write_stats(p, "generate", {"rows": len(df)})
