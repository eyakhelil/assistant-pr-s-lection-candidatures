"""Tests unitaires pour l'extraction structurée (correspondance de compétences par mot entier)."""
from src.preprocessing.build_structured import skill_match


def test_skill_match_whole_word_only():
    skills = {"accounting": ["excel", "audit", "sap"]}
    # "excel" ne doit pas matcher "excellent" ni "sap" matcher "asap".
    assert skill_match("excellent candidate, reply asap", "accounting", skills) == 0
    assert skill_match("proficient in excel and sap reporting", "accounting", skills) == 2
