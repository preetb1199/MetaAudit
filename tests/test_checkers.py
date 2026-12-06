"""Targeted regression tests for Section 7 math, symbolic, and trivia checker fixes."""
from __future__ import annotations

from metaaudit.data.tasks import sympy_equiv, trivia_correct, trivia_pred
from metaaudit.data.verifiable import is_equiv


def test_large_integer_exact_equality_rejects_off_by_one():
    """Large integers off by 1 must NEVER pass via relative tolerance."""
    assert is_equiv("28121600", "28121600") is True
    assert is_equiv("28121601", "28121600") is False
    assert is_equiv("4022031", "4022030") is False
    assert is_equiv("10000001", "10000000") is False
    assert sympy_equiv("28121601", "28121600") is False


def test_exact_rational_equivalence():
    assert is_equiv(r"\frac{2}{4}", r"\frac{1}{2}") is True
    assert is_equiv("3/6", r"\frac{1}{2}") is True
    assert is_equiv("1000000/3", "1000001/3") is False
    assert is_equiv("0.5", "1/2") is True


def test_sympy_trig_pi_degrees_sets_and_tuples():
    assert sympy_equiv(r"\sin(\frac{\pi}{6})", r"\frac{1}{2}") is True
    assert sympy_equiv(r"90^\circ", "90") is True
    assert sympy_equiv(r"\{1, 2\}", r"\{2, 1\}") is True
    assert sympy_equiv(r"\{1, 2\}", r"\{1, 3\}") is False
    assert sympy_equiv("(1, 2)", "(1, 2)") is True
    assert sympy_equiv("(2, 1)", "(1, 2)") is False


def test_trivia_natural_wrapper_vs_verbose_shotgun():
    p1 = trivia_pred("Brief thought.\nAnswer: **The answer is George Orwell.**")
    assert p1 == "George Orwell"
    assert trivia_correct(p1, ["George Orwell", "Eric Blair"]) is True
    # Verbose multi-entity hedging must still be rejected
    p2 = trivia_pred("Answer: It might be Sydney, or possibly Canberra or Melbourne depending on history.")
    assert trivia_correct(p2, ["Canberra"]) is False
