"""Tests for the Stage 4 script helpers."""

import importlib.util
import json
from pathlib import Path

import pytest

from dory_router.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "run_labels", REPO_ROOT / "scripts" / "run_labels.py"
)
assert _spec and _spec.loader
run_labels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_labels)


def test_reuse_copies_only_split_questions(tmp_path: Path) -> None:
    src, dest = tmp_path / "pilot.jsonl", tmp_path / "labels" / "answers.jsonl"
    src.write_text("".join(json.dumps({"key": k, "loops": 1}) + "\n" for k in "abc"), "utf-8")
    assert run_labels.reuse(src, dest, {"a", "c"}) == 2
    assert run_labels.reuse(src, dest, {"a", "b", "c"}) == 0  # only on the first run


def test_reuse_missing_source_is_an_error(tmp_path: Path) -> None:
    dest = tmp_path / "answers.jsonl"
    with pytest.raises(FileNotFoundError, match="--reuse"):
        run_labels.reuse(tmp_path / "typo.jsonl", dest, {"a"})
    assert not dest.exists()  # nothing written, so a corrected --reuse still works
