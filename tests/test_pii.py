from src.validation import checks as c
from tests.conftest import make_df


def test_email_detected():
    assert c.check_pii(make_df(text="contact: jean.dupont@mail.com " * 10))


def test_phone_detected():
    assert c.check_pii(make_df(text="tel +216 71 123 456 " * 10))


def test_no_pii_on_real_data(splits):
    for df in splits.values():
        assert c.check_pii(df) == []
