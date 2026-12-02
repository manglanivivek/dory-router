"""Turn graded answers into router labels: the cheapest loop count that answered correctly."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any, Literal

Label = int | Literal["unsolved", "pending"]


def label_of(correct_by_loops: dict[int, bool], loop_counts: Iterable[int]) -> Label:
    """Smallest loop count that was correct, trying them in order.

    "pending": a lower loop count has not been run yet, so the label isn't known.
    "unsolved": every loop count was tried and all were wrong (kept out of training).
    """
    for loops in sorted(loop_counts):
        if loops not in correct_by_loops:
            return "pending"
        if correct_by_loops[loops]:
            return loops
    return "unsolved"


def build_labels(records: Iterable[dict[str, Any]], loop_counts: Iterable[int]) -> dict[str, Label]:
    """Label every question key that has at least one graded answer."""
    by_key: dict[str, dict[int, bool]] = defaultdict(dict)
    for r in records:
        by_key[r["key"]][r["loops"]] = bool(r["correct"])
    counts = tuple(loop_counts)
    return {key: label_of(results, counts) for key, results in by_key.items()}
