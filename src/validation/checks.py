"""Contrôles qualité réutilisables (pipeline + tests). Chaque contrôle renvoie une liste d'erreurs."""
import hashlib
import re

import pandera as pa
from pandera import Check, Column

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?:\+?\d[\s().-]?){9,}")


def text_hash(t):
    return hashlib.sha1(" ".join(str(t).split()).encode()).hexdigest()


def raw_schema(p):
    return pa.DataFrameSchema({
        "candidate_id": Column(str, unique=True),
        "text": Column(str, nullable=False),
        "category": Column(str),
        "years_declared": Column(float, Check.in_range(0, p["structured"]["max_experience"]), nullable=True),
        "test_score": Column(float, Check.in_range(0, 100), nullable=True),
    }, coerce=True)


def final_schema(p):
    return pa.DataFrameSchema({
        "candidate_id": Column(str, unique=True),
        "text": Column(str, Check.str_length(min_value=p["text"]["min_chars"])),
        "category": Column(str),
        "years_experience": Column(float, Check.in_range(0, p["structured"]["max_experience"])),
        "degree_level": Column(str, Check.isin(p["structured"]["degrees"])),
        "test_score": Column(float, Check.in_range(0, 100), nullable=True),
        "has_test": Column(int, Check.isin([0, 1])),
        "skill_match": Column(int, Check.ge(0)),
        "score": Column(float, Check.in_range(0, 1)),
        "label": Column(int, Check.isin([0, 1])),
    }, coerce=True)


def check_schema(df, schema):
    try:
        schema.validate(df, lazy=True)
        return []
    except pa.errors.SchemaErrors as e:
        return [f"schéma : {len(e.failure_cases)} violation(s)\n{e.failure_cases.head(5)}"]


def check_missing(df, cols, max_rate):
    errs = []
    for c in cols:
        r = df[c].isna().mean()
        if r > max_rate:
            errs.append(f"valeurs manquantes '{c}' = {r:.1%} > {max_rate:.1%}")
    return errs


def check_duplicates(df, max_rate):
    r = df["text"].map(text_hash).duplicated().mean()
    return [f"doublons de texte = {r:.1%} > {max_rate:.1%}"] if r > max_rate else []


def check_pii(df):
    errs = []
    for name, rx in (("e-mail", EMAIL), ("téléphone", PHONE)):
        n = df["text"].astype(str).str.contains(rx).sum()
        if n:
            errs.append(f"PII détectée ({name}) dans {n} CV")
    return errs


def check_consistency(df, tol):
    errs = []
    if df["text"].isna().any() or df["years_experience"].isna().any():
        errs.append("échantillons sans texte ou sans données structurées")
    both = df.dropna(subset=["years_from_text"])
    bad = (both["years_experience"] - both["years_from_text"]).abs() > tol
    if bad.any():
        errs.append(f"expérience structurée incohérente avec le texte pour {int(bad.sum())} CV")
    if ((df["has_test"] == 1) != df["test_score"].notna()).any():
        errs.append("has_test incohérent avec test_score (absence non marquée)")
    return errs


def check_leakage(train, val, test):
    errs = []
    sets = {"train": train, "val": val, "test": test}
    names = list(sets)
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = sets[names[i]], sets[names[j]]
            ids = set(a["candidate_id"]) & set(b["candidate_id"])
            hs = set(a["text"].map(text_hash)) & set(b["text"].map(text_hash))
            if ids:
                errs.append(f"fuite : {len(ids)} candidate_id communs {names[i]}/{names[j]}")
            if hs:
                errs.append(f"fuite : {len(hs)} textes communs {names[i]}/{names[j]}")
    return errs
