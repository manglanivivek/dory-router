"""Fixed train / validation / test splits, created once and saved before any training."""

from __future__ import annotations

import json
from pathlib import Path

from dory_router.data import Question, select_subset

SPLITS = ("test", "val", "train")
# Questions per dataset and split (Stage 4 decision: 400 train + 100 val + 150 test, ~60% MATH-500
# because it's where extra loops mattered in the pilot).
SPLIT_SIZES = {
    "gsm8k": {"test": 30, "val": 20, "train": 80},
    "math500": {"test": 90, "val": 60, "train": 240},
    "humaneval": {"test": 30, "val": 20, "train": 80},
}


class SplitError(RuntimeError):
    """Raised when the saved splits no longer match what the code and data produce."""


def make_splits(by_dataset: dict[str, list[Question]], seed: int) -> dict[str, list[str]]:
    """Cut each dataset's fixed, level-balanced shuffle into consecutive blocks: test, val, train.

    Test comes first, so the pilot questions (the first 10 of each shuffle) land in test, where
    all four loop counts are needed anyway, and a larger train split later never changes test.
    """
    splits: dict[str, list[str]] = {s: [] for s in SPLITS}
    for name, sizes in SPLIT_SIZES.items():
        total = sum(sizes.values())
        ordered = select_subset(by_dataset[name], total, seed)
        if len(ordered) < total:
            raise SplitError(f"{name} has {len(ordered)} questions, splits need {total}")
        start = 0
        for split in SPLITS:
            splits[split] += [q.key for q in ordered[start : start + sizes[split]]]
            start += sizes[split]
    return splits


def load_or_create_splits(
    path: Path, by_dataset: dict[str, list[Question]], seed: int
) -> dict[str, list[str]]:
    """Return the saved splits, creating the file on first use.

    If the file exists but the code or data would now produce different splits, refuse rather
    than quietly reshuffle: a question must never move between train and test.
    """
    splits = make_splits(by_dataset, seed)
    if path.exists():
        saved: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8"))["splits"]
        if saved != splits:
            raise SplitError(f"{path} differs from the splits the current code and data produce")
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "sizes": SPLIT_SIZES, "splits": splits}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return splits
