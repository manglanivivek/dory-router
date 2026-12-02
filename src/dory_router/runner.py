"""Run questions at several loop counts, grade them, and append results to a JSONL file.

Resumable: each finished (question, loops) pair is one line, written and flushed at once.
Re-running the same command skips pairs that are already in the file, so a crash or a
closed laptop loses at most the answer in progress.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from dory_router.client import Completion, LoopServerManager, stable_seed
from dory_router.config import Config
from dory_router.data import Question
from dory_router.grading import grade


class RunnerError(RuntimeError):
    """Raised when a results file can't be safely resumed."""


def run_settings(cfg: Config) -> dict[str, Any]:
    """Everything that can change an answer. Stored with every record."""
    return {
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "top_k": cfg.top_k,
        "min_p": cfg.min_p,
        "kv_cache_mode": cfg.kv_cache_mode,
    }


def load_records(path: Path) -> list[dict[str, Any]]:
    """Read finished results. A half-written last line (from a crash) is dropped and the
    file rewritten without it, so new lines are never appended onto a broken one."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if len(records) != len([ln for ln in lines if ln.strip()]):
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return records


def regrade(records: list[dict[str, Any]], questions: list[Question]) -> list[dict[str, Any]]:
    """Re-score saved answers with the current graders (no model calls).

    Grader fixes then never cost GPU time. Records for unknown questions are dropped.
    """
    by_key = {q.key: q for q in questions}
    out = []
    for r in records:
        if r["key"] not in by_key:
            continue
        completion = Completion(**{f.name: r[f.name] for f in fields(Completion)})
        g = grade(by_key[r["key"]], completion)
        out.append({**r, "correct": g.correct, "extracted": g.extracted, "grade_method": g.method})
    return out


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_grid(
    cfg: Config,
    questions: list[Question],
    loop_counts: Iterable[int],
    out_path: Path,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Answer every question at every loop count (skipping finished ones); return all records.

    Work is grouped by loop count because changing it restarts llama-server.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_records(out_path)
    settings = run_settings(cfg)
    mismatched = [r["key"] for r in records if r.get("settings") != settings]
    if mismatched:
        raise RunnerError(
            f"{out_path} holds {len(mismatched)} answers made with other settings than "
            f"{settings}; use a new output file so one results file never mixes settings"
        )
    done = {(r["key"], r["loops"]) for r in records}
    with LoopServerManager(cfg) as manager:
        for loops in loop_counts:
            todo = [q for q in questions if (q.key, loops) not in done]
            for i, q in enumerate(todo, 1):
                completion = manager.client(loops).complete(q.prompt, seed=stable_seed(q.key))
                g = grade(q, completion)
                record = {
                    "key": q.key,
                    "dataset": q.dataset,
                    "qid": q.qid,
                    "meta": {k: v for k, v in q.meta.items() if k != "code_prompt"},
                    "correct": g.correct,
                    "extracted": g.extracted,
                    "grade_method": g.method,
                    "settings": settings,
                    **asdict(completion),
                }
                _append(out_path, record)
                records.append(record)
                log(
                    f"loops={loops} [{i}/{len(todo)}] {q.key}: "
                    f"{'OK ' if g.correct else 'BAD'} ({g.method}) "
                    f"{completion.output_tokens} tok {completion.latency_s:.0f}s"
                )
    return records
