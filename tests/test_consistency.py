from src.validation import checks as c
from tests.conftest import make_df


def test_inconsistent_experience_detected():
    assert c.check_consistency(make_df(years_from_text=20.0), tol=1)


def test_unmarked_missing_test_detected():
    assert c.check_consistency(make_df(has_test=0), tol=1)


def test_consistency_on_real_data(splits, params):
    for df in splits.values():
        assert c.check_consistency(df, params["quality"]["years_tolerance"]) == []
