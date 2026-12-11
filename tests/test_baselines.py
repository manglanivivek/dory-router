"""Tests for the reference routers (hand-made answers, no model)."""

from typing import Any

import pytest

from dory_router.baselines import baselines, build_grid, compute_cost, oracle

LOOPS = [1, 2, 3, 4]


def rec(key: str, loops: int, correct: bool, tokens: int, cut: bool = False) -> dict[str, Any]:
    return {
        "key": key,
        "loops": loops,
        "correct": correct,
        "output_tokens": tokens,
        "latency_s": 10.0 * loops,
        "finish_reason": "length" if cut else "stop",
    }


RECORDS = [
    # easy: right everywhere
    *(rec("a", n, True, 100) for n in LOOPS),
    # needs loop 3
    rec("b", 1, False, 200, cut=True), rec("b", 2, False, 200, cut=True),
    rec("b", 3, True, 100), rec("b", 4, True, 100),
    # unsolved
    *(rec("c", n, False, 50) for n in LOOPS),
]  # fmt: skip


def test_compute_is_loops_times_tokens() -> None:
    assert compute_cost(rec("x", 3, True, 100)) == 300


def test_oracle_picks_cheapest_correct_or_lowest() -> None:
    grid = build_grid(RECORDS, ["a", "b", "c"], LOOPS)
    assert oracle(grid, LOOPS) == {"a": 1, "b": 3, "c": 1}


def test_baseline_table() -> None:
    table = baselines(build_grid(RECORDS, ["a", "b", "c"], LOOPS), LOOPS)
    assert table["always-1"]["correct"] == 1 and table["always-1"]["cutoffs"] == 1
    assert table["always-4"]["correct"] == 2 and table["always-4"]["compute"] == 4 * 250
    assert table["always-4"]["compute_pct_of_max"] == 100.0
    # oracle: a@1 (100) + b@3 (300) + c@1 (50) = 450 loop-tokens, 2 of 3 right
    assert table["oracle"]["correct"] == 2 and table["oracle"]["compute"] == 450
    assert table["oracle"]["compute_pct_of_max"] == 45.0
    # random = mean of always-k: correct 1, 1, 2, 2
    assert table["random"]["correct"] == 1.5


def test_missing_answer_is_an_error() -> None:
    with pytest.raises(ValueError, match="missing"):
        build_grid(RECORDS[:-1], ["a", "b", "c"], LOOPS)
