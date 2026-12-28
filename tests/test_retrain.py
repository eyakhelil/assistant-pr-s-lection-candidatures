"""Tests unitaires pour la règle de promotion champion/challenger de retrain.py."""
from scripts.retrain import compute_promotion_margin, should_promote


def test_promotion_margin_blocks_noise_gain():
    margin = compute_promotion_margin(n_std=2.0, fallback_margin=0.0035)
    assert margin > 0.002
    # Un gain inférieur à la marge (ex: +0.0005 comme 0.9841 vs 0.9836) ne doit pas promouvoir
    assert should_promote(0.9836, 0.9841, margin) is False
    assert should_promote(0.9836, 0.9836 + margin * 0.99, margin) is False
    # Un gain strictement supérieur à la marge autorise la promotion
    assert should_promote(0.9836, 0.9836 + margin + 0.001, margin) is True
