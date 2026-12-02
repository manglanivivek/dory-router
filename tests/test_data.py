"""Tests for dataset parsing, hash checking and reproducible subsets."""

from pathlib import Path

import pytest

import dory_router.data as data_mod
from dory_router.config import load_config
from dory_router.data import (
    DataError,
    Question,
    Source,
    fetch,
    load_questions,
    parse_gsm8k,
    parse_humaneval,
    parse_math500,
    select_subset,
)


def test_parse_gsm8k_takes_answer_after_hashes() -> None:
    [q] = parse_gsm8k([{"question": "2+2?", "answer": "2+2=<<2+2=4>>4\n#### 4"}])
    assert (q.key, q.reference) == ("gsm8k/0", "4")
    assert q.prompt.startswith("2+2?") and "\\boxed{}" in q.prompt


def test_parse_math500_keeps_level() -> None:
    row = {"problem": "p", "answer": "\\frac{1}{2}", "subject": "Algebra", "level": 3,
           "unique_id": "test/algebra/1.json"}  # fmt: skip
    [q] = parse_math500([row])
    assert q.meta == {"level": 3, "subject": "Algebra"} and q.reference == "\\frac{1}{2}"


def test_parse_humaneval_keeps_tests_and_entry_point() -> None:
    row = {"task_id": "HumanEval/0", "prompt": "def f():\n", "entry_point": "f",
           "test": "def check(c): pass", "canonical_solution": "x"}  # fmt: skip
    [q] = parse_humaneval([row])
    assert q.reference == "def check(c): pass" and q.meta["entry_point"] == "f"
    assert "```python\ndef f():\n```" in q.prompt


def test_fetch_rejects_wrong_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "x.jsonl").write_text("tampered", encoding="utf-8")
    monkeypatch.setitem(data_mod.SOURCES, "x", Source("http://unused", "0" * 64, "x.jsonl"))
    with pytest.raises(DataError, match="sha256"):
        fetch("x", tmp_path)


def qs(n: int, levels: int | None = None) -> list[Question]:
    return [
        Question("d", str(i), "p", "a", meta={} if levels is None else {"level": i % levels + 1})
        for i in range(n)
    ]


def test_subset_is_deterministic_and_a_prefix() -> None:
    pool = qs(100)
    small = select_subset(pool, 10, seed=0)
    assert small == select_subset(pool, 10, seed=0)
    assert select_subset(pool, 30, seed=0)[:10] == small  # growing keeps earlier picks
    assert select_subset(pool, 10, seed=1) != small


def test_subset_balances_levels() -> None:
    picked = select_subset(qs(100, levels=5), 10, seed=0)
    assert sorted(q.meta["level"] for q in picked) == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert select_subset(qs(100, levels=5), 40, seed=0)[:10] == picked


def test_subset_larger_than_pool() -> None:
    assert len(select_subset(qs(5), 50, seed=0)) == 5


@pytest.mark.parametrize(("name", "size"), [("gsm8k", 1319), ("math500", 500), ("humaneval", 164)])
def test_real_files_if_downloaded(name: str, size: int) -> None:
    raw = load_config().raw_data_dir
    if not (raw / data_mod.SOURCES[name].filename).exists():
        pytest.skip("dataset not downloaded (run scripts/pilot.py once)")
    questions = load_questions(name, raw)
    assert len(questions) == size and len({q.key for q in questions}) == size
