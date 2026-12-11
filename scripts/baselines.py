"""Stage 5: score the reference routers on the test split (no GPU, no model calls).

python scripts/baselines.py

Reads the Stage 4 answers (runs/labels/answers.jsonl), regrades them with the current graders,
and writes results/stage5-baselines.json: always-k, random and oracle routers, overall and per
dataset. Compute = loop count x output tokens.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from dory_router.baselines import baselines, build_grid
from dory_router.config import REPO_ROOT, load_config
from dory_router.data import DATASETS, load_questions
from dory_router.runner import load_records, regrade

RESULTS = REPO_ROOT / "results"


def rounded(table: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Readable numbers for the committed JSON."""
    return {
        name: {
            "correct": row["correct"],
            "n": row["n"],
            "accuracy_pct": round(100 * row["accuracy"], 1),
            "compute_loop_tokens": round(row["compute"]),
            "compute_pct_of_max": row["compute_pct_of_max"],
            "gpu_hours": round(row["latency_s"] / 3600, 2),
            "cutoffs": round(row["cutoffs"], 1),
        }
        for name, row in table.items()
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[union-attr]
    cfg = load_config()
    test = json.loads((RESULTS / "stage4-splits.json").read_text(encoding="utf-8"))["splits"][
        "test"
    ]
    questions = [q for name in DATASETS for q in load_questions(name, cfg.raw_data_dir)]
    in_test = set(test)  # regrade only what is scored: HumanEval grading runs model code
    answers = load_records(cfg.runs_dir / "labels" / "answers.jsonl")
    records = regrade([r for r in answers if r["key"] in in_test], questions)
    loops = sorted(cfg.loop_counts)

    groups = {"all": test, **{ds: [k for k in test if k.startswith(ds + "/")] for ds in DATASETS}}
    tables = {
        g: rounded(baselines(build_grid(records, keys, loops), loops)) for g, keys in groups.items()
    }
    out = {
        "split": "test",
        "compute": "loop count x output tokens; cut-off answers count in full",
        "baselines": tables,
        "command": "python scripts/baselines.py",
    }
    path = RESULTS / "stage5-baselines.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    for group, table in tables.items():
        print(f"\n{group}")
        print(f"  {'router':<9} {'correct':>9} {'acc%':>6} {'compute%':>9} {'GPU h':>6} {'cut':>5}")
        for name, r in table.items():
            print(
                f"  {name:<9} {r['correct']:>5}/{r['n']:<3} {r['accuracy_pct']:>6} "
                f"{r['compute_pct_of_max']:>9} {r['gpu_hours']:>6} {r['cutoffs']:>5}"
            )
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
