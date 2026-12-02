"""Tests for the GSM8K / MATH graders and the grade() dispatcher, including tricky formats."""

import time

import pytest

from dory_router.client import Completion
from dory_router.data import Question
from dory_router.grading import (
    grade,
    grade_gsm8k,
    grade_math,
    last_boxed,
    math_equal,
    math_match,
    normalize,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so \\boxed{42}.", "42"),
        ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),  # nested braces
        ("first \\boxed{1} then \\boxed{2}", "2"),  # last one wins
        ("\\fbox{7}", "7"),
        ("no box here", None),
        ("\\boxed{\\frac{1}{2", None),  # unbalanced (cut off)
    ],
)
def test_last_boxed(text: str, expected: str | None) -> None:
    assert last_boxed(text) == expected


@pytest.mark.parametrize(
    ("answer", "gold", "correct"),
    [
        ("\\boxed{1,000}", "1000", True),  # thousands separator
        ("\\boxed{\\$5}", "5", True),  # dollar sign
        ("\\boxed{5 dollars}", "5", True),
        ("\\boxed{-3}", "-3", True),
        ("\\boxed{-3}", "3", False),  # sign matters
        ("\\boxed{18.00}", "18", True),
        ("The answer is 18.", "18", True),  # no box: last number
        ("\\boxed{17}", "18", False),
        ("I don't know", "18", False),
    ],
)
def test_grade_gsm8k(answer: str, gold: str, correct: bool) -> None:
    assert grade_gsm8k(answer, gold).correct is correct


def test_grade_gsm8k_prefers_box_over_later_numbers() -> None:
    g = grade_gsm8k("\\boxed{18} (I checked 3 times)", "18")
    assert (g.correct, g.method) == (True, "boxed")


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("\\frac{1}{2}", "0.5"),
        ("\\dfrac{1}{2}", "\\frac{1}{2}"),
        ("\\frac12", "\\frac{1}{2}"),
        ("1/2", "\\frac{1}{2}"),
        (".35625", "0.35625"),
        ("-\\frac{3}{4}", "-0.75"),
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
        ("10\\text{ cm}", "10"),  # trailing unit
        ("90^\\circ", "90"),
        ("50\\%", "50"),
        ("x = 5", "5"),
        ("\\text{(C)}", "(C)"),
        ("\\sqrt2", "\\sqrt{2}"),
        ("1{,}000", "1000"),  # LaTeX thousands separator
        ("6 - 5i", "6-5i"),
    ],
)
def test_math_equal_true(pred: str, gold: str) -> None:
    assert math_equal(pred, gold)


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("\\frac{1}{3}", "0.33"),  # exact comparison, no rounding
        ("(1,2)", "12"),  # a tuple is not a thousands number
        ("x+y=5", "5"),  # only a lone short variable is stripped
        ("\\frac{1}{0}", "0"),
        ("2", "-2"),
        ("0.333333333333", "\\frac{1}{3}"),  # two plain numbers: exact, sympy not consulted
        ("\\text{nylevE}", "\\text{Evelyn}"),  # words never go to sympy (E*v*e*... anagram)
        ("\\sqrt{3}", "\\sqrt{2}"),
        ("(x+1)^2", "x^2+1"),
        ("[1,2)", "[1,2]"),  # interval ends differ (sympy can't parse: no match)
    ],
)
def test_math_equal_false(pred: str, gold: str) -> None:
    assert not math_equal(pred, gold)


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("2\\sqrt{2}", "\\sqrt{8}"),
        ("\\frac{1}{2}\\sqrt{3}", "\\frac{\\sqrt{3}}{2}"),
        ("\\frac{3\\sqrt{2}}{2}", "\\frac{3}{\\sqrt{2}}"),
        ("x^2+2x+1", "(x+1)^2"),
        ("-5i+6", "6-5i"),
        ("-q+p", "p - q"),
    ],
)
def test_symbolic_fallback(pred: str, gold: str) -> None:
    assert math_match(pred, gold) == "sympy"


def test_normalize_is_idempotent() -> None:
    once = normalize("\\left( 3, \\dfrac{\\pi}{2} \\right).")
    assert normalize(once) == once


def test_grade_math_requires_box() -> None:
    assert grade_math("The answer is 5", "5").method == "no_box"
    assert grade_math("\\boxed{5}", "5").correct


def completion(answer: str, finish: str = "stop") -> Completion:
    return Completion(1, answer, "", 10, 5, finish, 1.0, None, None, None)


def test_cutoff_is_always_wrong() -> None:
    q = Question("gsm8k", "0", "p", "18")
    assert grade(q, completion("\\boxed{18}")).correct
    g = grade(q, completion("\\boxed{18}", finish="length"))
    assert (g.correct, g.method) == (False, "cutoff")


def test_unknown_dataset_rejected() -> None:
    with pytest.raises(ValueError, match="no grader"):
        grade(Question("trivia", "0", "p", "x"), completion("x"))


@pytest.mark.parametrize("pred", ["10^{10^{10}}", "2^{100000}", "(x+1)^{999}"])
def test_huge_powers_skip_sympy_quickly(pred: str) -> None:
    start = time.monotonic()
    assert not math_equal(pred, "5")
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("boxed", ["3{,}000", "3\\,000", "\\$3{,}000", "3,000"])
def test_gsm8k_latex_thousands_separators(boxed: str) -> None:
    assert grade_gsm8k("\\boxed{" + boxed + "}", "3000").correct
