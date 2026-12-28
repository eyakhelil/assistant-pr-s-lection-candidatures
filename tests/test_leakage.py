from src.validation import checks as c
from tests.conftest import make_df


def test_leak_by_id_detected():
    a, b, d = make_df(3), make_df(3).assign(candidate_id=["x", "y", "c0"]), make_df(3)
    assert c.check_leakage(a, b.assign(text=["t1" * 100, "t2" * 100, "t3" * 100]),
                           d.assign(candidate_id=["p", "q", "r"], text=["u1" * 100, "u2" * 100, "u3" * 100]))


def test_no_leakage_on_real_data(splits):
    assert c.check_leakage(splits["train"], splits["val"], splits["test"]) == []
