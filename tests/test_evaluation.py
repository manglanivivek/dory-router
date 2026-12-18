"""Tests for Stage 7 evaluation helpers."""

from typing import Any

import pytest

from dory_router.evaluation import (
    always_runs,
    cascade_runs,
    cut_off_keys,
    failure_rows,
    paired_bootstrap,
    with_budget,
)
from dory_router.router import Setting


def ans(loops: int, correct: bool, tokens: int, cut: bool = False) -> dict[str, Any]:
    return {
        "loops": loops,
        "correct": correct,
        "output_tokens": tokens,
        "latency_s": tokens / 100,
        "finish_reason": "length" if cut else "stop",
        "extracted": "x",
        "meta": {"level": 5},
    }


GRID = {
    "easy": {n: ans(n, True, 1000) for n in (1, 4)},
    "runaway": {1: ans(1, False, 8192, cut=True), 4: ans(4, True, 2000)},
    "short_miss": {1: ans(1, False, 500), 4: ans(4, True, 500)},
    "hard": {1: ans(1, False, 8192, cut=True), 4: ans(4, False, 8192, cut=True)},
}
KEYS = list(GRID)
CASCADE = Setting(4, None, 8192)


def test_cut_off_keys_picks_test_cutoffs_at_the_asked_loops() -> None:
    records = [
        {"key": "m/1", "loops": 1, "finish_reason": "length"},
        {"key": "m/1", "loops": 4, "finish_reason": "stop"},
        {"key": "m/2", "loops": 4, "finish_reason": "length"},
        {"key": "m/3", "loops": 2, "finish_reason": "length"},  # loop not asked
        {"key": "train/9", "loops": 1, "finish_reason": "length"},  # not a test question
    ]
    keys = {"m/1", "m/2", "m/3"}
    assert cut_off_keys(records, keys, [4, 1]) == {1: ["m/1"], 4: ["m/2"]}


def test_runs_cost_and_escalation() -> None:
    four = always_runs(GRID, KEYS, 4)
    assert [r[1] for r in four] == [4000, 8000, 2000, 32768]
    cascade = cascade_runs(GRID, KEYS, CASCADE)
    assert [r[3] for r in cascade] == [False, True, False, True]
    assert cascade[1][1] == 8192 + 4 * 2000  # aborted loop-1 tokens still count
    with pytest.raises(ValueError, match="threshold"):
        cascade_runs(GRID, KEYS, Setting(4, 0.5, None))


def test_paired_bootstrap_identical_routers_have_zero_width_gap() -> None:
    four = always_runs(GRID, KEYS, 4)
    r = paired_bootstrap(four, four, resamples=200, seed=0)
    assert r["accuracy_diff_pts"] == {"observed": 0.0, "ci95": [0.0, 0.0]}
    assert r["compute_pct"]["observed"] == 100.0
    assert (r["only_a_right"], r["only_b_right"]) == (0, 0)


def test_paired_bootstrap_counts_disagreements_and_is_reproducible() -> None:
    a, b = cascade_runs(GRID, KEYS, CASCADE), always_runs(GRID, KEYS, 4)
    r = paired_bootstrap(a, b, resamples=500, seed=1)
    assert (r["only_a_right"], r["only_b_right"]) == (0, 1)  # short_miss: loop 1 kept, wrong
    assert r["accuracy_diff_pts"]["observed"] == -25.0
    lo, hi = r["accuracy_diff_pts"]["ci95"]
    assert lo <= -25.0 <= hi <= 0.0
    assert r == paired_bootstrap(a, b, resamples=500, seed=1)
    with pytest.raises(ValueError, match="same"):
        paired_bootstrap(a, b[:2], resamples=10, seed=0)


def test_failure_rows_explain_each_miss() -> None:
    rows = failure_rows(GRID, KEYS, cascade_runs(GRID, KEYS, CASCADE))
    assert [r["key"] for r in rows] == ["short_miss", "hard"]
    assert rows[0]["why"].startswith("loop 1 finished wrong")
    assert rows[1]["why"] == "cut off at every loop count"
    assert rows[1]["by_loop"] == {1: "cut off", 4: "cut off"} and rows[1]["level"] == 5


def test_with_budget_replaces_only_rerun_answers() -> None:
    rerun = ans(1, True, 12000)
    new = with_budget(GRID, [{**rerun, "key": "runaway"}, {**rerun, "key": "not-test"}])
    assert new["runaway"][1]["output_tokens"] == 12000
    assert new["runaway"][4] is not None and GRID["runaway"][1]["output_tokens"] == 8192
    assert "not-test" not in new
