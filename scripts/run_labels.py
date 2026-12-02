"""Stage 4: answer the split questions and turn the results into router labels.

python scripts/run_labels.py --reuse runs/pilot/pilot.jsonl   # first run: keep pilot answers
python scripts/run_labels.py                                  # later: just continue

- Test questions run at every loop count (needed to measure baselines honestly).
- Train/val questions stop at their first correct loop count (that is their label).
- Work/rest breaks and the heat guard come from [pacing] in config/default.toml.
- Resumable: stop it any time and run the same command again.

Raw answers go to runs/labels/answers.jsonl (git-ignored). The splits are saved once to
results/stage4-splits.json; labels and a summary go to results/stage4-labels.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from dory_router.config import REPO_ROOT, load_config
from dory_router.data import DATASETS, load_questions
from dory_router.labels import Label, build_labels
from dory_router.pacing import Pacer
from dory_router.runner import load_records, regrade, run_grid, run_with_retries
from dory_router.splits import SPLITS, load_or_create_splits

RESULTS = REPO_ROOT / "results"


def reuse(source: Path, dest: Path, keys: set[str]) -> int:
    """Copy finished answers for `keys` from an earlier run into a new answers file.

    Only on the first run (dest missing); run_grid still refuses them if settings differ.
    A missing source is an error, not "nothing to reuse": an empty answers file would block
    any later --reuse and silently redo the work.
    """
    if dest.exists():
        return 0
    if not source.is_file():
        raise FileNotFoundError(f"--reuse file not found: {source}")
    kept = [r for r in load_records(source) if r["key"] in keys]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    return len(kept)


def summarize(
    records: list[dict[str, Any]], labels: dict[str, Label], splits: dict[str, list[str]]
) -> dict[str, Any]:
    """Label counts per split and dataset, plus GPU time and temperatures."""
    counts = {
        split: {
            ds: dict(
                sorted(
                    Counter(
                        str(labels.get(k, "pending")) for k in keys if k.startswith(ds + "/")
                    ).items()
                )
            )
            for ds in DATASETS
        }
        for split, keys in splits.items()
    }
    temps = [r["gpu_temp_c"] for r in records if r.get("gpu_temp_c") is not None]
    return {
        "label_counts": counts,
        "answers": len(records),
        "gpu_hours": round(sum(r["latency_s"] for r in records) / 3600, 1),
        "gpu_temp_c": {"mean": round(statistics.mean(temps), 1), "max": max(temps)}
        if temps
        else None,
        "labels": {k: labels.get(k, "pending") for keys in splits.values() for k in keys},
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reuse", type=Path, help="earlier answers file to start from")
    args = parser.parse_args()
    cfg = load_config()

    by_dataset = {name: load_questions(name, cfg.raw_data_dir) for name in DATASETS}
    splits = load_or_create_splits(RESULTS / "stage4-splits.json", by_dataset, cfg.subset_seed)
    by_key = {q.key: q for qs in by_dataset.values() for q in qs}
    questions = [by_key[k] for split in SPLITS for k in splits[split]]
    out = cfg.runs_dir / "labels" / "answers.jsonl"
    if args.reuse:
        print(f"reused {reuse(args.reuse, out, {q.key for q in questions})} earlier answers")

    pacer = Pacer(cfg.work_s, cfg.rest_s, cfg.pause_at_c, cfg.resume_at_c)
    records = run_with_retries(
        lambda: run_grid(
            cfg,
            questions,
            cfg.loop_counts,
            out,
            early_stop=set(splits["train"]) | set(splits["val"]),
            before_answer=pacer.before_answer,
        ),
        progress=lambda: len(load_records(out)),
    )
    records = regrade(records, questions)  # current graders, no model calls
    summary = summarize(records, build_labels(records, cfg.loop_counts), splits)
    summary["command"] = "python scripts/run_labels.py"
    path = RESULTS / "stage4-labels.json"
    path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    for split, per_ds in summary["label_counts"].items():
        for ds, c in per_ds.items():
            print(f"{split:<6} {ds:<10} {c}")
    print(
        f"{summary['answers']} answers, {summary['gpu_hours']} GPU hours, "
        f"GPU temp {summary['gpu_temp_c']}"
    )
    print(f"labels saved to {path}")


if __name__ == "__main__":
    main()
