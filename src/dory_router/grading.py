"""Graders: decide whether a model answer is correct.

- GSM8K: the number in the last \\boxed{} (else the last number in the answer) must equal
  the gold number.
- MATH-500: the last \\boxed{} must match the gold answer after normalisation, or be the same
  number (so \\frac{1}{2} == 0.5 == 1/2), or, as a last resort, the same expression by SymPy
  (2\\sqrt{2} == \\sqrt{8}).
- HumanEval: the code must pass the unit tests (see `code_runner`).

An answer cut off at max_tokens is always wrong (decided in Stage 2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from dory_router.client import Completion
from dory_router.code_runner import build_program, extract_code, run_program
from dory_router.data import Question

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
SYMPY_MAX_CHARS = 200  # longer answers skip SymPy: parsing/expanding them can get slow
_WORD = re.compile(r"[a-zA-Z]{3,}")  # a word (after LaTeX commands are removed)
_SYMPY_SAFE = re.compile(r"[0-9a-zA-Z+\-*/^(){}\\.]+")  # no , _ = [ ] | < > etc.
_HUGE_POWER = re.compile(r"\^\{?-?\d{3,}|\^\{[^}]*\^")  # exponent >= 100, or nested powers


@dataclass(frozen=True)
class Grade:
    """Result of grading one answer."""

    correct: bool
    extracted: str | None  # what we read as the model's final answer
    method: str  # how it was decided, e.g. "boxed", "last_number", "cutoff", "tests"


def last_boxed(text: str) -> str | None:
    """Return the contents of the last \\boxed{...} (or \\fbox{...}), braces balanced."""
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    # "\boxed 5" style (no braces) is rare; only accept a brace right after the command.
    if text[start:i].strip() not in ("\\boxed", "\\fbox"):
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None  # unbalanced: cut off


def _strip_text_wrappers(s: str) -> str:
    """Drop a trailing unit like '10\\text{ cm}', then unwrap remaining \\text{X} to X."""
    s = re.sub(r"\\(?:text|mbox|mathrm)\{\s+[^{}]*\}$", "", s)  # unit: '\text{ cm}' at the end
    return re.sub(r"\\(?:text|mbox|mathrm|textbf)\{([^{}]*)\}", r"\1", s)


def normalize(answer: str) -> str:
    """Canonical string form of a math answer, so cosmetic differences don't matter."""
    s = answer.strip()
    s = _strip_text_wrappers(s)
    for old, new in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", "")):
        s = s.replace(old, new)
    for junk in ("\\displaystyle", "\\!", "\\,", "\\;", "\\:", "\\ ", "$", "^\\circ", "^{\\circ}"):
        s = s.replace(junk, "")
    s = s.replace("\\%", "").replace("%", "").replace("{,}", ",")  # 1{,}000 -> 1,000
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)  # \frac12 -> \frac{1}{2}
    s = re.sub(r"\\sqrt(\d+)", r"\\sqrt{\1}", s)  # \sqrt2 -> \sqrt{2}
    s = re.sub(r"\s+", "", s).rstrip(".")
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    # "x=5" -> "5", but only for a short variable name on the left (not "x+y=5").
    m = re.fullmatch(r"[a-zA-Z]{1,2}=(.+)", s)
    if m:
        s = m.group(1)
    return s


def to_number(s: str) -> Fraction | None:
    """Parse a normalised answer as an exact number: 5, -3, 0.35625, .5, 1/2, \\frac{1}{2}."""
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        sign, num, den = m.groups()
        if int(den) == 0:
            return None
        value = Fraction(int(num), int(den))
        return -value if sign else value
    try:
        return Fraction(s)  # handles ints, decimals and "a/b"
    except (ValueError, ZeroDivisionError):
        return None


def symbolic_equal(p: str, g: str) -> bool:
    """Last resort: parse both normalised answers with SymPy's LaTeX parser and compare.

    Without variables the difference is checked numerically; with variables it must
    expand to zero (polynomial identity). Both are fast; the general `simplify` can hang.
    `parse_latex` is a grammar-based parser, not `eval`, so answers cannot run code.
    """
    if max(len(p), len(g)) > SYMPY_MAX_CHARS:
        return False
    # The parser silently drops what it doesn't understand (subscripts: 52_8 == 52_8+1; lists:
    # "1,-2" == "1,-2+1"), so only plain expressions go to it. Words are also excluded:
    # SymPy reads "Evelyn" as E*v*e*l*y*n, which would match its anagrams.
    for s in (p, g):
        if not _SYMPY_SAFE.fullmatch(s) or _WORD.search(re.sub(r"\\[a-zA-Z]+", "", s)):
            return False
        # SymPy evaluates integer powers at once: 10^{10^{10}} would never finish.
        if _HUGE_POWER.search(s):
            return False
    from sympy import N, expand
    from sympy.parsing.latex import parse_latex

    try:
        diff = parse_latex(p) - parse_latex(g)
        if not diff.free_symbols:
            return bool(abs(complex(N(diff))) < 1e-9)
        return bool(expand(diff) == 0)
    except Exception:  # unparseable or not numeric (tuples, text, intervals): no match
        return False


def math_match(pred: str, gold: str) -> str | None:
    """How two answers match ("exact", "number" or "sympy"), or None if they don't."""
    p, g = normalize(pred), normalize(gold)
    if p == g:
        return "exact"
    pn, gn = to_number(p), to_number(g)
    if pn is not None and gn is not None:
        return "number" if pn == gn else None  # two plain numbers: exact answer, no sympy
    return "sympy" if symbolic_equal(p, g) else None


def math_equal(pred: str, gold: str) -> bool:
    """True if two answers are equal: same normalised text, same number, or same expression."""
    return math_match(pred, gold) is not None


def grade_gsm8k(answer: str, gold: str) -> Grade:
    """Compare the last number in the final \\boxed{} (else in the answer) with the gold."""
    boxed = last_boxed(answer)
    # Normalising the box turns 3{,}000 and 1\,200 into plain 3000 / 1200 before reading numbers.
    if boxed is not None:
        source, method = normalize(boxed), "boxed"
    else:
        source, method = answer, "last_number"
    numbers = _NUMBER.findall(source)
    if not numbers:
        return Grade(False, boxed, method)
    pred = numbers[-1].replace(",", "")
    gold_n = Fraction(gold.replace(",", ""))
    try:
        return Grade(Fraction(pred) == gold_n, pred, method)
    except ValueError:
        return Grade(False, pred, method)


def grade_math(answer: str, gold: str) -> Grade:
    """MATH-500 requires a \\boxed{} answer (the prompt asks for one)."""
    boxed = last_boxed(answer)
    if boxed is None:
        return Grade(False, None, "no_box")
    match = math_match(boxed, gold)
    return Grade(match is not None, boxed, match or "no_match")


def grade_code(answer: str, question: Question) -> Grade:
    """HumanEval: run the answer's code against the unit tests in a separate process."""
    code = extract_code(answer)
    if code is None:
        return Grade(False, None, "no_code")
    program = build_program(
        question.meta["code_prompt"], code, question.reference, question.meta["entry_point"]
    )
    result = run_program(program)
    return Grade(result.passed, code, "timeout" if result.timed_out else "tests")


def grade(question: Question, completion: Completion) -> Grade:
    """Grade a completion for its question; an answer cut off at max_tokens is wrong."""
    if completion.finish_reason == "length":
        return Grade(False, None, "cutoff")
    if question.dataset == "gsm8k":
        return grade_gsm8k(completion.answer, question.reference)
    if question.dataset == "math500":
        return grade_math(completion.answer, question.reference)
    if question.dataset == "humaneval":
        return grade_code(completion.answer, question)
    raise ValueError(f"no grader for dataset {question.dataset!r}")
