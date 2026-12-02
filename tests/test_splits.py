"""Tests for the fixed train / val / test splits."""

import json
from pathlib import Path

import pytest

from dory_router.data import Question, select_subset
from dory_router.splits import SPLIT_SIZES, SplitError, load_or_create_splits, make_splits


def fake_data() -> dict[str, list[Question]]:
    out = {}
    for name, sizes in SPLIT_SIZES.items():
        n = sum(sizes.values()) + 7
        levels = name == "math500"
        out[name] = [
            Question(name, str(i), f"p{i}", "1", {"level": f"L{i % 5}"} if levels else {})
            for i in range(n)
        ]
    return out


def test_sizes_disjoint_and_deterministic() -> None:
    data = fake_data()
    splits = make_splits(data, seed=0)
    for split in ("test", "val", "train"):
        expected = sum(sizes[split] for sizes in SPLIT_SIZES.values())
        assert len(splits[split]) == expected
    all_keys = [k for keys in splits.values() for k in keys]
    assert len(all_keys) == len(set(all_keys))
    assert make_splits(data, seed=0) == splits


def test_pilot_questions_land_in_test() -> None:
    data = fake_data()
    splits = make_splits(data, seed=0)
    pilot = {q.key for name in data for q in select_subset(data[name], 10, 0)}
    assert pilot <= set(splits["test"])


def test_saved_splits_are_reused_and_guarded(tmp_path: Path) -> None:
    data, path = fake_data(), tmp_path / "splits.json"
    first = load_or_create_splits(path, data, seed=0)
    assert load_or_create_splits(path, data, seed=0) == first
    with pytest.raises(SplitError, match="differs"):
        load_or_create_splits(path, data, seed=1)  # would reshuffle: refused
    assert json.loads(path.read_text(encoding="utf-8"))["splits"] == first


def test_too_few_questions_rejected() -> None:
    data = fake_data()
    data["humaneval"] = data["humaneval"][:50]
    with pytest.raises(SplitError, match="humaneval"):
        make_splits(data, seed=0)
