"""Pilot run: a few questions per dataset at every loop count, to measure real cost.

python scripts/pilot.py            # 10 per dataset (resumable: re-run to continue)
python scripts/pilot.py --n 3      # quicker

Raw answers go to runs/pilot/pilot.jsonl (git-ignored). A small summary with per-dataset
accuracy, tokens, time and full-run estimates is written to results/stage3-pilot.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from typing import Any

from dory_router.config import REPO_ROOT, load_config
from dory_router.data import DATASETS, load_questions, select_subset
from dory_router.runner import regrade, run_grid

# Candidate full-run sizes shown before Stage 3 (questions per dataset).
PLANS = {
    "small": {"gsm8k": 150, "math500": 100, "humaneval": 50},
    "medium": {"gsm8k": 300, "math500": 200, "humaneval": 100},
    "large": {"gsm8k": 500, "math500": 300, "humaneval": 164},
}
RESTART_S = 20  # rough llama-server restart cost, paid once per loop count per run


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per dataset and loop count: accuracy, tokens, latency; plus full-run hour estimates."""
    cells: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        cells[(r["dataset"], r["loops"])].append(r)
    per_cell = {
        f"{ds}/loops{loops}": {
            "n": len(rs),
            "accuracy": sum(r["correct"] for r in rs) / len(rs),
            "cutoffs": sum(r["finish_reason"] == "length" for r in rs),
            "mean_output_tokens": statistics.mean(r["output_tokens"] for r in rs),
            "mean_latency_s": statistics.mean(r["latency_s"] for r in rs),
            "grade_methods": dict(sorted(Counter(r["grade_method"] for r in rs).items())),
        }
        for (ds, loops), rs in sorted(cells.items())
    }
    # Seconds to answer one question at every loop count = sum of per-loop mean latencies.
    per_question_s: dict[str, float] = defaultdict(float)
    for (ds, _), rs in cells.items():
        per_question_s[ds] += statistics.mean(r["latency_s"] for r in rs)
    estimates = {
        plan: round((sum(sizes[ds] * per_question_s[ds] for ds in sizes) + 4 * RESTART_S) / 3600, 1)
        for plan, sizes in PLANS.items()
        if all(ds in per_question_s for ds in sizes)
    }
    return {
        "cells": per_cell,
        "seconds_per_question_all_loops": {k: round(v, 1) for k, v in per_question_s.items()},
        "estimated_hours": estimates,
        "plans": PLANS,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows console
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10, help="questions per dataset")
    args = parser.parse_args()

    questions = [
        q
        for name in DATASETS
        for q in select_subset(load_questions(name, cfg.raw_data_dir), args.n, cfg.subset_seed)
    ]
    records = run_grid(cfg, questions, cfg.loop_counts, cfg.runs_dir / "pilot" / "pilot.jsonl")
    # Re-score with the current graders, so grader fixes apply to answers already saved.
    summary = summarize(regrade(records, questions))
    summary["command"] = f"python scripts/pilot.py --n {args.n}"
    out = REPO_ROOT / "results" / "stage3-pilot.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n{'cell':<22} {'n':>3} {'acc':>5} {'cut':>4} {'tokens':>7} {'latency':>8}")
    for name, c in summary["cells"].items():
        print(
            f"{name:<22} {c['n']:>3} {c['accuracy']:>5.0%} {c['cutoffs']:>4} "
            f"{c['mean_output_tokens']:>7.0f} {c['mean_latency_s']:>7.0f}s"
        )
    print("\nseconds per question (all 4 loops):", summary["seconds_per_question_all_loops"])
    print("estimated hours for full runs:", summary["estimated_hours"])
    print(f"summary saved to {out}")


if __name__ == "__main__":
    main()
