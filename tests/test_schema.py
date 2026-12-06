from src.validation import checks as c
from tests.conftest import make_df


def test_schema_ok(params):
    assert c.check_schema(make_df(), c.final_schema(params)) == []


def test_schema_rejects_bad_experience(params):
    assert c.check_schema(make_df(years_experience=99.0), c.final_schema(params))


def test_schema_rejects_unknown_degree(params):
    assert c.check_schema(make_df(degree_level="wizard"), c.final_schema(params))


def test_schema_rejects_test_score_out_of_range(params):
    assert c.check_schema(make_df(test_score=150.0), c.final_schema(params))
