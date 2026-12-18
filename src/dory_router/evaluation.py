"""Stage 7 evaluation: confidence ranges, failure table, and a bigger-budget re-check.

All of it works on saved answers (no model calls). A "run" is what one router did on one
question: (final answer, loop-tokens spent, seconds, escalated?), as in `router.run_one`.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from dory_router.baselines import Grid, compute_cost
from dory_router.router import Answer, Setting, run_one

Run = tuple[Answer, int, float, bool]


def cut_off_keys(
    records: Iterable[Mapping[str, Any]], keys: Collection[str], loops: Iterable[int]
) -> dict[int, list[str]]:
    """For each loop count, the questions in `keys` whose answer hit the token cap."""
    wanted = set(loops)
    out: dict[int, list[str]] = {n: [] for n in sorted(wanted)}
    for r in records:
        if r["key"] in keys and r["loops"] in wanted and r["finish_reason"] == "length":
            out[r["loops"]].append(r["key"])
    return {n: sorted(ks) for n, ks in out.items()}


def always_runs(grid: Grid, keys: Sequence[str], loops: int) -> list[Run]:
    """Every question answered at `loops`."""
    return [
        (grid[k][loops], compute_cost(grid[k][loops]), float(grid[k][loops]["latency_s"]), False)
        for k in keys
    ]


def cascade_runs(grid: Grid, keys: Sequence[str], setting: Setting) -> list[Run]:
    """The length cascade (no text signal, so the probability is ignored)."""
    if setting.threshold is not None:
        raise ValueError("cascade_runs needs a setting without a text threshold")
    return [run_one(0.0, grid[k], setting) for k in keys]


def paired_bootstrap(
    a: Sequence[Run], b: Sequence[Run], resamples: int, seed: int
) -> dict[str, Any]:
    """95% ranges for router `a` vs router `b` on the same questions.

    Each resample draws the questions with replacement and scores both routers on that
    same draw ("paired"), so question difficulty cancels out of the comparison.
    """
    if len(a) != len(b) or not a:
        raise ValueError("both routers must be scored on the same, non-empty question list")
    ok_a = np.array([bool(r[0]["correct"]) for r in a])
    ok_b = np.array([bool(r[0]["correct"]) for r in b])
    cost_a, cost_b = np.array([r[1] for r in a]), np.array([r[1] for r in b])
    sec_a, sec_b = np.array([r[2] for r in a]), np.array([r[2] for r in b])
    n = len(a)
    idx = np.random.default_rng(seed).integers(0, n, size=(resamples, n))

    def summary(observed: float, samples: np.ndarray[Any, Any]) -> dict[str, Any]:
        lo, hi = np.percentile(samples, [2.5, 97.5])
        return {
            "observed": round(float(observed), 1),
            "ci95": [round(float(lo), 1), round(float(hi), 1)],
        }

    return {
        "n": n,
        "resamples": resamples,
        "accuracy_diff_pts": summary(
            100 * (ok_a.sum() - ok_b.sum()) / n,
            100 * (ok_a[idx].sum(1) - ok_b[idx].sum(1)) / n,
        ),
        "compute_pct": summary(
            100 * cost_a.sum() / cost_b.sum(), 100 * cost_a[idx].sum(1) / cost_b[idx].sum(1)
        ),
        "gpu_time_pct": summary(
            100 * sec_a.sum() / sec_b.sum(), 100 * sec_a[idx].sum(1) / sec_b[idx].sum(1)
        ),
        "only_a_right": int((ok_a & ~ok_b).sum()),
        "only_b_right": int((ok_b & ~ok_a).sum()),
    }


def status(answer: Mapping[str, Any]) -> str:
    """'right', 'cut off' or 'wrong'."""
    if answer["correct"]:
        return "right"
    return "cut off" if answer["finish_reason"] == "length" else "wrong"


def failure_rows(grid: Grid, keys: Sequence[str], runs: Sequence[Run]) -> list[dict[str, Any]]:
    """One row per question the router got wrong, with what every loop count did."""
    rows = []
    for k, (answer, _, _, escalated) in zip(keys, runs, strict=True):
        if answer["correct"]:
            continue
        by_loop = {n: status(a) for n, a in sorted(grid[k].items())}
        right_at = [n for n, s in by_loop.items() if s == "right"]
        if not right_at:
            why = (
                "cut off at every loop count"
                if all(s == "cut off" for s in by_loop.values())
                else "wrong at every loop count"
            )
        elif escalated:
            why = f"escalated, loop {answer['loops']} wrong; right at loop {right_at}"
        else:
            why = f"loop 1 finished wrong, so no escalation; right at loop {right_at}"
        rows.append(
            {
                "key": k,
                "level": grid[k][1].get("meta", {}).get("level"),
                "by_loop": by_loop,
                "escalated": escalated,
                "extracted": answer.get("extracted"),
                "why": why,
            }
        )
    return rows


def with_budget(grid: Grid, reruns: Iterable[Mapping[str, Any]]) -> Grid:
    """The grid with re-run answers (bigger token budget) in place of the originals."""
    out = {k: dict(by_loop) for k, by_loop in grid.items()}
    for r in reruns:
        if r["key"] in out:
            out[r["key"]][r["loops"]] = dict(r)
    return out
