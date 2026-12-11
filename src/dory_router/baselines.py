"""Reference routers, scored on saved answers (no model calls).

Every test question has an answer at every loop count, so any routing policy can be scored
by looking up the answer it would have picked. A policy is just {question key: loop count}.

Compute = loop count x output tokens (the shared block runs once per loop for every
generated token). Cut-off answers count with all their tokens: the compute was spent.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

Grid = dict[str, dict[int, dict[str, Any]]]  # key -> loops -> answer record


def compute_cost(record: Mapping[str, Any]) -> int:
    """Loop-tokens spent on one answer."""
    return int(record["loops"]) * int(record["output_tokens"])


def build_grid(
    records: Iterable[Mapping[str, Any]], keys: Iterable[str], loop_counts: list[int]
) -> Grid:
    """Index answers by question and loop count; every (key, loops) pair must be present."""
    keys = list(keys)
    wanted = set(keys)
    grid: Grid = {k: {} for k in keys}
    for r in records:
        if r["key"] in wanted and r["loops"] in loop_counts:
            grid[r["key"]][r["loops"]] = dict(r)
    missing = [(k, n) for k in keys for n in loop_counts if n not in grid[k]]
    if missing:
        raise ValueError(f"{len(missing)} answers missing, e.g. {missing[:3]}")
    return grid


def evaluate(policy: Mapping[str, int], grid: Grid) -> dict[str, Any]:
    """Accuracy and cost of answering each question at the loop count the policy picks."""
    picked = [grid[k][n] for k, n in policy.items()]
    correct = sum(bool(r["correct"]) for r in picked)
    return {
        "n": len(picked),
        "correct": correct,
        "accuracy": correct / len(picked),
        "compute": sum(compute_cost(r) for r in picked),
        "latency_s": sum(float(r["latency_s"]) for r in picked),
        "cutoffs": sum(r["finish_reason"] == "length" for r in picked),
    }


def always(loops: int, grid: Grid) -> dict[str, int]:
    """Every question at the same loop count."""
    return dict.fromkeys(grid, loops)


def oracle(grid: Grid, loop_counts: list[int]) -> dict[str, int]:
    """The router's target: the cheapest correct loop count (its label), else the lowest."""
    ordered = sorted(loop_counts)
    return {
        k: next((n for n in ordered if by_loops[n]["correct"]), ordered[0])
        for k, by_loops in grid.items()
    }


def random_expected(grid: Grid, loop_counts: list[int]) -> dict[str, Any]:
    """Expected score of picking a loop count uniformly at random (exact, no sampling)."""
    runs = [evaluate(always(n, grid), grid) for n in loop_counts]
    mean = {
        f: sum(r[f] for r in runs) / len(runs)
        for f in ("correct", "accuracy", "compute", "latency_s", "cutoffs")
    }
    return {"n": runs[0]["n"], **mean}


def baselines(grid: Grid, loop_counts: list[int]) -> dict[str, dict[str, Any]]:
    """All reference routers, with compute as a share of always-max-loops."""
    table = {f"always-{n}": evaluate(always(n, grid), grid) for n in loop_counts}
    table["random"] = random_expected(grid, loop_counts)
    table["oracle"] = evaluate(oracle(grid, loop_counts), grid)
    full = table[f"always-{max(loop_counts)}"]["compute"]
    for row in table.values():
        row["compute_pct_of_max"] = round(100 * row["compute"] / full, 1)
    return table
