"""Benchmark questions: pinned downloads, loading, prompts and reproducible subsets.

Every source is pinned to an exact commit and checked against a SHA-256, so the same
config always yields the same questions. Files go to `raw_data_dir` (git-ignored).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATASETS = ("gsm8k", "math500", "humaneval")

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
CODE_INSTRUCTION = (
    "Complete the following Python function. Reply with the complete function, including "
    "any imports it needs, in a single ```python code block."
)


class DataError(RuntimeError):
    """Raised when a download fails or a file does not match its pinned hash."""


@dataclass(frozen=True)
class Source:
    """One pinned benchmark file."""

    url: str
    sha256: str
    filename: str


SOURCES = {
    "gsm8k": Source(
        "https://raw.githubusercontent.com/openai/grade-school-math/"
        "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "gsm8k_test.jsonl",
    ),
    "math500": Source(
        "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/"
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
        "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        "math500_test.jsonl",
    ),
    "humaneval": Source(
        "https://raw.githubusercontent.com/openai/human-eval/"
        "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        "HumanEval.jsonl.gz",
    ),
}


@dataclass(frozen=True)
class Question:
    """One benchmark item, ready to send to the model and grade."""

    dataset: str
    qid: str
    prompt: str  # exactly what the model receives
    reference: str  # gold answer (math) or test code (humaneval)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Globally unique id, e.g. 'gsm8k/17'. Also the seed key."""
        return f"{self.dataset}/{self.qid}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, raw_dir: Path) -> Path:
    """Return the local path of dataset `name`, downloading it first if needed.

    The hash is checked every time, so a corrupted or swapped file is never used.
    """
    src = SOURCES[name]
    path = raw_dir / src.filename
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(src.url, timeout=120) as resp:
                tmp.write_bytes(resp.read())
        except OSError as e:
            raise DataError(f"download of {name} failed: {e}") from e
        tmp.replace(path)
    actual = _sha256(path)
    if actual != src.sha256:
        raise DataError(f"{path} has sha256 {actual}, expected {src.sha256}; delete it and retry")
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_gsm8k(rows: list[dict[str, Any]]) -> list[Question]:
    """GSM8K: the gold answer is the text after '####' in the worked solution."""
    return [
        Question(
            dataset="gsm8k",
            qid=str(i),
            prompt=f"{r['question']}\n\n{MATH_INSTRUCTION}",
            reference=r["answer"].split("####")[-1].strip(),
        )
        for i, r in enumerate(rows)
    ]


def parse_math500(rows: list[dict[str, Any]]) -> list[Question]:
    """MATH-500: gold answer is given separately; keep level and subject as metadata."""
    return [
        Question(
            dataset="math500",
            qid=r["unique_id"],
            prompt=f"{r['problem']}\n\n{MATH_INSTRUCTION}",
            reference=r["answer"],
            meta={"level": int(r["level"]), "subject": r["subject"]},
        )
        for r in rows
    ]


def parse_humaneval(rows: list[dict[str, Any]]) -> list[Question]:
    """HumanEval: the model completes a function; `reference` holds the unit tests."""
    return [
        Question(
            dataset="humaneval",
            qid=r["task_id"],
            prompt=f"{CODE_INSTRUCTION}\n\n```python\n{r['prompt']}```",
            reference=r["test"],
            meta={"entry_point": r["entry_point"], "code_prompt": r["prompt"]},
        )
        for r in rows
    ]


_PARSERS = {"gsm8k": parse_gsm8k, "math500": parse_math500, "humaneval": parse_humaneval}


def load_questions(name: str, raw_dir: Path) -> list[Question]:
    """Download (if needed), verify and parse one dataset."""
    if name not in _PARSERS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return _PARSERS[name](_read_jsonl(fetch(name, raw_dir)))


def select_subset(questions: list[Question], n: int, seed: int) -> list[Question]:
    """Pick `n` questions reproducibly.

    Questions with a "level" (MATH) are balanced across levels by taking one from each
    level in turn; others are a plain shuffle. Either way the result for `n` is a prefix
    of the result for any larger `n`, so growing a subset never discards finished work.
    """
    rng = random.Random(seed)
    groups: dict[Any, list[Question]] = defaultdict(list)
    for q in questions:
        groups[q.meta.get("level")].append(q)
    queues = []
    for level in sorted(groups, key=str):
        group = groups[level][:]
        rng.shuffle(group)
        queues.append(group)
    picked: list[Question] = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop(0))
    return picked
