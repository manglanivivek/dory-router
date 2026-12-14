"""Tests for the router: target, estimated answers, routing rule and setting choice."""

from typing import Any

import numpy as np
import pytest

from dory_router.router import (
    Setting,
    choose_setting,
    estimated_table,
    make_model,
    needs_more,
    oof_probabilities,
    run_one,
    simulate,
)

LOOPS = [1, 2, 3, 4]


def ans(correct: bool, tokens: int, cut: bool = False) -> dict[str, Any]:
    return {
        "correct": correct,
        "output_tokens": tokens,
        "latency_s": tokens / 100,
        "finish_reason": "length" if cut else "stop",
    }


EASY = {n: ans(True, 1000) for n in LOOPS}  # right everywhere
RUNAWAY = {
    1: ans(False, 8192, cut=True),
    2: ans(True, 2000),
    3: ans(True, 2000),
    4: ans(True, 2000),
}
HARD = {n: ans(False, 3000) for n in LOOPS}  # unsolved, finishes short and wrong


def test_needs_more_counts_unsolved_and_rejects_pending() -> None:
    assert needs_more([1, 2, 4, "unsolved"]).tolist() == [False, True, True, True]
    with pytest.raises(ValueError, match="pending"):
        needs_more([1, "pending"])


def test_estimated_table_fills_loops_above_the_label() -> None:
    known = {1: ans(False, 8192, cut=True), 2: ans(True, 2000)}
    table = estimated_table(2, known, LOOPS)
    assert table[1] is known[1] and table[2] is known[2]
    assert table[4]["correct"] and table[4]["output_tokens"] == 2000
    assert estimated_table("unsolved", HARD, LOOPS) == HARD


def test_run_one_text_cascade_and_loop1() -> None:
    s = Setting(4, threshold=0.5, abort_at=4096)
    assert run_one(0.9, RUNAWAY, s)[1:] == (4 * 2000, 20.0, True)  # straight to loop 4
    answer, cost, _, up = run_one(0.1, RUNAWAY, s)  # loop 1 aborted at 4096, then loop 4
    assert answer["correct"] and cost == 4096 + 4 * 2000 and up
    assert run_one(0.1, EASY, s)[1:] == (1000, 10.0, False)  # loop 1 finished short


def test_simulate_counts() -> None:
    r = simulate([0.1, 0.1, 0.1], [EASY, RUNAWAY, HARD], Setting(2, abort_at=8192))
    assert (r["correct"], r["escalated"], r["cutoffs"]) == (2, 1, 0)
    assert r["compute"] == 1000 + (8192 + 2 * 2000) + 3000


def test_choose_setting_picks_cheapest_within_the_drop() -> None:
    tables, probs = [EASY, EASY, RUNAWAY, HARD], [0.1, 0.2, 0.3, 0.9]
    # always-4 gets 3 right. Cheapest match: abort just above HARD's 3000 tokens, redo at loop 2
    s = choose_setting(probs, tables, LOOPS, 0.0, use_text=False, use_cascade=True)
    assert s == Setting(2, None, 3072)
    # text only: must send RUNAWAY (p=0.3) up, so the threshold lands at or below 0.3
    s = choose_setting(probs, tables, LOOPS, 0.0, use_text=True, use_cascade=False)
    assert s.threshold is not None and s.threshold <= 0.3 and s.abort_at is None
    # a 25-point drop (1 of 4) allows plain loop 1 when the miss is short and cheap
    short_miss = {1: ans(False, 1000), **{n: ans(True, 1000) for n in LOOPS[1:]}}
    tables = [EASY, EASY, short_miss, HARD]
    s = choose_setting(probs, tables, LOOPS, 25.0, use_text=True, use_cascade=True)
    assert s.threshold is None and s.abort_at is None


def test_model_learns_an_obvious_pattern() -> None:
    easy = [f"add {i} and {i + 1}" for i in range(20)]
    hard = [f"prove the integral identity number {i} over the complex plane" for i in range(20)]
    y = np.array([False] * 20 + [True] * 20)
    probs = oof_probabilities(easy + hard, y, folds=5, seed=0)
    assert probs[:20].max() < probs[20:].min()
    assert make_model().fit(easy + hard, y).predict(["add 3 and 4"]).tolist() == [False]
