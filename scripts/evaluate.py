"""Stage 7: how sure is the Stage 6 result, where does it fail, and does it hold at 16K tokens?

python scripts/evaluate.py

No GPU. Reads the Stage 4 answers, the Stage 6 router settings and, if present, the bigger-
budget re-run from scripts/recheck_budget.py. Writes results/stage7-eval.json and the chart
results/stage7-accuracy-vs-compute.png.
- Paired bootstrap (10,000 resamples) of the length cascade vs always-4 on the test split.
- Per-dataset accuracy and compute.
- One row per test question the cascade gets wrong, with what every loop count did.
- 16K re-check: the cut-off loop-1 and loop-4 answers re-run with 16,384 tokens, re-scored.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dory_router.baselines import Grid, build_grid  # noqa: E402
from dory_router.config import REPO_ROOT, load_config  # noqa: E402
from dory_router.data import DATASETS, load_questions  # noqa: E402
from dory_router.evaluation import (  # noqa: E402
    Run,
    always_runs,
    cascade_runs,
    cut_off_keys,
    failure_rows,
    paired_bootstrap,
    with_budget,
)
from dory_router.router import Setting  # noqa: E402
from dory_router.runner import load_records, regrade  # noqa: E402

RESULTS = REPO_ROOT / "results"
RESAMPLES = 10_000
BIG_BUDGET = 16384
RECHECK_LOOPS = [1, 4]


def score(runs: list[Run], full: float) -> dict[str, Any]:
    """Correct count and compute share for a list of runs."""
    correct = sum(bool(r[0]["correct"]) for r in runs)
    return {
        "correct": correct,
        "n": len(runs),
        "accuracy_pct": round(100 * correct / len(runs), 1),
        "compute_pct_of_always4": round(100 * sum(r[1] for r in runs) / full, 1),
    }


def per_dataset(grid: Grid, keys: list[str], cascade: Setting) -> dict[str, Any]:
    """Cascade vs always-1 and always-4 within each dataset (compute vs that dataset's always-4)."""
    out = {}
    for ds in DATASETS:
        ks = [k for k in keys if k.startswith(ds + "/")]
        full = sum(r[1] for r in always_runs(grid, ks, 4))
        out[ds] = {
            "always-1": score(always_runs(grid, ks, 1), full),
            "cascade": score(cascade_runs(grid, ks, cascade), full),
            "always-4": score(always_runs(grid, ks, 4), full),
        }
    return out


def recheck(
    grid: Grid,
    keys: list[str],
    original: list[dict[str, Any]],
    questions: list[Any],
    abort_at: int,
    seed: int,
) -> dict[str, Any]:
    """Re-score always-1, always-4 and the cascade with the 16K re-run answers swapped in."""
    path = load_config().runs_dir / f"recheck-{BIG_BUDGET}" / "answers.jsonl"
    expected = cut_off_keys(original, set(keys), RECHECK_LOOPS)
    reruns = regrade(load_records(path), questions)
    done = {(r["key"], r["loops"]) for r in reruns}
    todo = sum(len(ks) for ks in expected.values())
    missing = [(k, n) for n, ks in expected.items() for k in ks if (k, n) not in done]
    if missing:
        return {"status": f"incomplete: {todo - len(missing)}/{todo} re-run answers done"}
    small = {k: {n: grid[k][n] for n in RECHECK_LOOPS} for k in keys}
    big = with_budget(small, reruns)
    old = {(r["key"], r["loops"]): r for r in original}
    same_start = sum(
        r["reasoning"].startswith(old[r["key"], r["loops"]]["reasoning"][:2000]) for r in reruns
    )
    a1, a4 = always_runs(big, keys, 1), always_runs(big, keys, 4)
    full = sum(r[1] for r in a4)

    def cascade_at(limit: int) -> dict[str, Any]:
        runs = cascade_runs(big, keys, Setting(4, None, limit))
        return {
            **score(runs, full),
            "escalated": sum(r[3] for r in runs),
            "vs_always4": paired_bootstrap(runs, a4, RESAMPLES, seed),
        }

    return {
        "status": "complete",
        "max_tokens": BIG_BUDGET,
        "reran": {str(n): len(ks) for n, ks in expected.items()},
        "now_correct": sum(bool(r["correct"]) for r in reruns),
        "still_cut_off": sum(r["finish_reason"] == "length" for r in reruns),
        "same_first_2000_chars_as_8k_run": f"{same_start}/{len(reruns)}",
        "gpu_hours": round(sum(r["latency_s"] for r in reruns) / 3600, 2),
        "always-1": score(a1, full),
        "always-4": score(a4, full),
        # Stage 6 setting unchanged: loop 1 still gives up at 8K, loop 4 may now run to 16K.
        "cascade_stage6_setting": cascade_at(abort_at),
        # Variant: loop 1 also gets the full 16K before escalating.
        "cascade_abort_at_16k": cascade_at(BIG_BUDGET),
    }


def chart(points: dict[str, tuple[float, float]], path: Any) -> None:
    """Accuracy vs compute: fixed loop counts as a line, routers and oracle as points."""
    ink, ink2, grid_c = "#191919", "#666666", "#e6e6e6"
    fixed, router, ceiling = "#9c9c9c", "#257de0", "#f47230"
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ring: dict[str, Any] = {
        "markeredgecolor": "white",
        "markeredgewidth": 2,
        "markersize": 9,
        "zorder": 3,
    }
    xs, ys = zip(*(points[f"Always {n}"] for n in (1, 2, 3, 4)), strict=True)
    ax.plot(xs, ys, "-o", color=fixed, lw=2, label="Fixed loop count", **ring)
    for name in ("Length cascade", "Text + cascade", "Text only"):
        ax.plot(*points[name], "o", color=router, **ring)
    ax.plot([], [], "o", color=router, label="Routers (Stage 6)", **ring)
    ax.plot(*points["Oracle"], "D", color=ceiling, label="Oracle (perfect, not real)", **ring)
    labels = {
        "Always 1": (6, -12),
        "Always 2": (6, -12),
        "Always 3": (6, -12),
        "Always 4": (-24, -17),
        "Length cascade": (-32, 9),
        "Text + cascade": (8, -13),
        "Text only": (-30, 8),
        "Oracle": (8, -3),
    }
    for name, (dx, dy) in labels.items():
        ax.annotate(
            name,
            points[name],
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            color=ink,
        )
    ax.set_xlim(0, 108)
    ax.set_ylim(82, 95)
    ax.set_xlabel("Compute (loops × output tokens, % of always-4)", fontsize=9, color=ink2)
    ax.set_ylabel("Correct on test (%)", fontsize=9, color=ink2)
    ax.set_title(
        "Accuracy vs compute, 150 test questions", fontsize=11, color=ink, loc="left", pad=16
    )
    ax.text(
        0,
        1.02,
        "8,192-token budget; cut-off answers count as wrong",
        transform=ax.transAxes,
        fontsize=8,
        color=ink2,
    )
    ax.grid(color=grid_c, lw=1)
    ax.tick_params(colors=ink2, labelsize=8, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[union-attr]
    cfg = load_config()
    loops = sorted(cfg.loop_counts)
    splits = json.loads((RESULTS / "stage4-splits.json").read_text(encoding="utf-8"))["splits"]
    stage6 = json.loads((RESULTS / "stage6-router.json").read_text(encoding="utf-8"))
    c = stage6["settings"]["cascade"]
    cascade = Setting(c["escalate_to"], c["text_threshold"], c["abort_at_tokens"])
    questions = [q for name in DATASETS for q in load_questions(name, cfg.raw_data_dir)]
    by_key = {q.key: q for q in questions}
    test = splits["test"]
    in_test = set(test)
    original = [r for r in load_records(cfg.runs_dir / "labels" / "answers.jsonl")]
    test_records = regrade([r for r in original if r["key"] in in_test], questions)
    grid = build_grid(test_records, test, loops)

    casc, a4 = cascade_runs(grid, test, cascade), always_runs(grid, test, 4)
    boot = paired_bootstrap(casc, a4, RESAMPLES, seed=cfg.subset_seed)
    failures = [
        {**row, "dataset": row["key"].split("/")[0], "gold": by_key[row["key"]].reference}
        for row in failure_rows(grid, test, casc)
    ]
    big = recheck(
        grid, test, test_records, questions, cascade.abort_at or BIG_BUDGET, cfg.subset_seed
    )

    full = sum(r[1] for r in a4)
    t6 = stage6["test"]
    points = {
        **{
            f"Always {n}": (
                score(always_runs(grid, test, n), full)["compute_pct_of_always4"],
                score(always_runs(grid, test, n), full)["accuracy_pct"],
            )
            for n in loops
        },
        "Length cascade": (
            score(casc, full)["compute_pct_of_always4"],
            score(casc, full)["accuracy_pct"],
        ),
        "Text + cascade": (t6["combined"]["compute_pct_of_max"], t6["combined"]["accuracy_pct"]),
        "Text only": (t6["text"]["compute_pct_of_max"], t6["text"]["accuracy_pct"]),
        "Oracle": (t6["oracle"]["compute_pct_of_max"], t6["oracle"]["accuracy_pct"]),
    }
    png = RESULTS / "stage7-accuracy-vs-compute.png"
    chart(points, png)

    out = {
        "cascade_setting": c,
        "cascade_vs_always4_8k": boot,
        "per_dataset_8k": per_dataset(grid, test, cascade),
        "cascade_failures_8k": failures,
        "recheck_16k": big,
        "chart": png.name,
        "command": "python scripts/evaluate.py",
    }
    path = RESULTS / "stage7-eval.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    print(f"cascade vs always-4 (8K), paired bootstrap x{RESAMPLES}:")
    for name in ("accuracy_diff_pts", "compute_pct", "gpu_time_pct"):
        print(f"  {name:<18} {boot[name]['observed']:>6}  95% {boot[name]['ci95']}")
    print(
        f"  only cascade right: {boot['only_a_right']}, only always-4 right: {boot['only_b_right']}"
    )
    for ds, rows in out["per_dataset_8k"].items():
        print(
            f"  {ds:<10}", {k: (v["correct"], v["compute_pct_of_always4"]) for k, v in rows.items()}
        )
    print(f"cascade misses: {len(failures)}")
    for f in failures:
        print(f"  {f['key']:<16} L{f['level']}  {f['by_loop']}  {f['why']}")
    print("16K re-check:", json.dumps(big, indent=1) if big.get("status") == "complete" else big)
    print(f"saved to {path} and {png}")


if __name__ == "__main__":
    main()
