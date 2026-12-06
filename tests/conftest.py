import pandas as pd
import pytest

from src.utils import load_params


@pytest.fixture(scope="session")
def params():
    return load_params()


@pytest.fixture(scope="session")
def splits(params):
    from pathlib import Path
    d = Path(params["paths"]["processed"])
    if not (d / "train.csv").exists():
        pytest.skip("lancer le pipeline avant les tests de données (make ci / dvc repro)")
    return {k: pd.read_csv(d / f"{k}.csv") for k in ("train", "val", "test")}


def make_df(n=5, **over):
    df = pd.DataFrame({
        "candidate_id": [f"c{i}" for i in range(n)],
        "text": [f"cv numero {i} " + "profil competent " * 20 for i in range(n)],
        "category": ["hr"] * n, "years_experience": [5.0] * n, "years_from_text": [5.0] * n,
        "degree_level": ["master"] * n, "test_score": [70.0] * n, "has_test": [1] * n,
        "skill_match": [3] * n, "score": [0.7] * n, "label": [1] * n})
    for k, v in over.items():
        df[k] = v
    return df
