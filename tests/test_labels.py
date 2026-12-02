"""Tests for turning graded answers into cheapest-correct-loop labels."""

import pytest

from dory_router.labels import Label, build_labels, label_of

LOOPS = (1, 2, 3, 4)


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ({1: True}, 1),
        ({1: False, 2: True}, 2),
        ({1: True, 2: False, 3: False, 4: False}, 1),  # full grid: still the cheapest correct
        ({1: False, 2: False, 3: False, 4: True}, 4),
        ({1: False, 2: False, 3: False, 4: False}, "unsolved"),
        ({1: False}, "pending"),  # loop 2 not run yet
        ({2: True}, "pending"),  # loop 1 missing: can't know it's the cheapest
    ],
)
def test_label_of(results: dict[int, bool], expected: Label) -> None:
    assert label_of(results, LOOPS) == expected


def test_build_labels() -> None:
    records = [
        {"key": "a", "loops": 1, "correct": False},
        {"key": "a", "loops": 2, "correct": True},
        {"key": "b", "loops": 1, "correct": True},
    ]
    assert build_labels(records, LOOPS) == {"a": 2, "b": 1}
