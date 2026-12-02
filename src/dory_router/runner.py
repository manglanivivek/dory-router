"""Run questions at several loop counts, grade them, and append results to a JSONL file.

Resumable: each finished (question, loops) pair is one line, written and flushed at once.
Re-running the same command skips pairs that are already in the file, so a crash or a
closed laptop loses at most the answer in progress.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Collection, Iterable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, TypeVar

from dory_router.client import ClientError, Completion, LoopServerManager, stable_seed
from dory_router.config import Config
from dory_router.data import Question
from dory_router.grading import grade
from dory_router.server import ServerError

T = TypeVar("T")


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


def run_with_retries(
    run: Callable[[], T],
    progress: Callable[[], int],
    *,
    retries: int = 5,
    wait_s: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> T:
    """Call `run()` until it returns, so one llama-server hiccup can't end a multi-day run.

    `run` must be resumable. A server or client error is logged and retried after `wait_s`;
    after `retries` failures in a row with no new answers (`progress()` unchanged) it gives up,
    so a permanent problem (wrong model path, say) still stops the run.
    """
    failures = 0
    while True:
        before = progress()
        try:
            return run()
        except (ClientError, ServerError) as e:
            failures = 1 if progress() > before else failures + 1
            if failures >= retries:
                raise
            log(f"run failed ({e}); retry {failures}/{retries - 1} in {wait_s:.0f}s")
            sleep(wait_s)


def run_grid(
    cfg: Config,
    questions: list[Question],
    loop_counts: Iterable[int],
    out_path: Path,
    log: Callable[[str], None] = print,
    *,
    early_stop: Collection[str] = (),
    before_answer: Callable[[], int | None] = lambda: None,
) -> list[dict[str, Any]]:
    """Answer every question at every loop count (skipping finished ones); return all records.

    Work is grouped by loop count because changing it restarts llama-server.
    early_stop: question keys that skip higher loop counts once one lower count was correct
    (enough to know the cheapest correct loop). Requires ascending `loop_counts`.
    before_answer: called before each request (e.g. a `Pacer`); may block, returns the GPU
    temperature, which is stored with the answer since a hot GPU runs slower.
    """
    loop_counts = list(loop_counts)
    if loop_counts != sorted(loop_counts):
        raise ValueError(f"loop_counts must be ascending, got {loop_counts}")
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
            solved_below = {r["key"] for r in records if r["correct"] and r["loops"] < loops}
            todo = [
                q
                for q in questions
                if (q.key, loops) not in done
                and not (q.key in early_stop and q.key in solved_below)
            ]
            for i, q in enumerate(todo, 1):
                gpu_temp_c = before_answer()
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
                    "gpu_temp_c": gpu_temp_c,
                    **asdict(completion),
                }
                _append(out_path, record)
                records.append(record)
                log(
                    f"loops={loops} [{i}/{len(todo)}] {q.key}: "
                    f"{'OK ' if g.correct else 'BAD'} ({g.method}) "
                    f"{completion.output_tokens} tok {completion.latency_s:.0f}s"
                    + (f" {gpu_temp_c}°C" if gpu_temp_c is not None else "")
                )
    return records
