import numpy as np

from src.validation import checks as c
from tests.conftest import make_df


def test_missing_rate_detected():
    assert c.check_missing(make_df(test_score=np.nan), ["test_score"], 0.2)


def test_duplicates_detected():
    df = make_df(text="meme texte " * 30)
    assert c.check_duplicates(df, 0.0)


def test_final_data_quality(splits, params):
    q = params["quality"]
    for df in splits.values():
        assert not c.check_missing(df, ["text", "years_experience"], 0.0)
        assert not c.check_missing(df, ["test_score"], q["max_missing_rate"])
        assert not c.check_duplicates(df, q["max_duplicate_rate"])
