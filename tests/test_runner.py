"""Tests for the resumable runner (fake model, no GPU)."""

import dataclasses
import json
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest

import dory_router.runner as runner_mod
from dory_router.client import Completion
from dory_router.config import load_config
from dory_router.data import Question
from dory_router.runner import RunnerError, load_records, regrade, run_grid, run_with_retries


class FakeClient:
    def __init__(self, loops: int, calls: list[tuple[str, int]]) -> None:
        self.loops, self.calls = loops, calls

    def complete(self, prompt: str, seed: int) -> Completion:
        self.calls.append((prompt, self.loops))
        answer = "\\boxed{4}" if self.loops >= 2 else "\\boxed{5}"
        return Completion(self.loops, answer, "", 10, 5, "stop", 1.0, None, None, None)


def fake_manager(calls: list[tuple[str, int]]) -> Any:
    class FakeManager:
        def __init__(self, cfg: object) -> None:
            pass

        def __enter__(self) -> "FakeManager":
            return self

        def __exit__(
            self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
        ) -> None:
            pass

        def client(self, loops: int) -> FakeClient:
            return FakeClient(loops, calls)

    return FakeManager


QUESTIONS = [Question("gsm8k", str(i), f"q{i}", "4") for i in range(2)]


def test_run_grid_grades_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(runner_mod, "LoopServerManager", fake_manager(calls))
    out = tmp_path / "r.jsonl"
    records = run_grid(load_config(), QUESTIONS, [1, 2], out, log=lambda s: None)
    assert [(r["key"], r["loops"], r["correct"]) for r in records] == [
        ("gsm8k/0", 1, False), ("gsm8k/1", 1, False), ("gsm8k/0", 2, True), ("gsm8k/1", 2, True)
    ]  # fmt: skip
    assert len(calls) == 4

    calls.clear()  # second run: everything is done, nothing is asked again
    assert len(run_grid(load_config(), QUESTIONS, [1, 2], out, log=lambda s: None)) == 4
    assert calls == []


def test_load_records_drops_half_written_line(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    out.write_text(json.dumps({"key": "a", "loops": 1}) + '\n{"key": "b", "lo', encoding="utf-8")
    assert load_records(out) == [{"key": "a", "loops": 1}]
    assert out.read_text(encoding="utf-8") == json.dumps({"key": "a", "loops": 1}) + "\n"


def test_regrade_uses_current_grader_and_drops_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_mod, "LoopServerManager", fake_manager([]))
    records = run_grid(load_config(), QUESTIONS, [1], tmp_path / "r.jsonl", log=lambda s: None)
    assert not records[0]["correct"]  # "5" vs gold "4"
    fixed_gold = [Question("gsm8k", "0", "q0", "5")]  # pretend the gold answer was corrected
    regraded = regrade(records, fixed_gold)
    assert [(r["key"], r["correct"]) for r in regraded] == [("gsm8k/0", True)]


def test_early_stop_skips_loops_after_first_correct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(runner_mod, "LoopServerManager", fake_manager(calls))
    temps = iter(range(60, 100))
    records = run_grid(
        load_config(),
        QUESTIONS,
        [1, 2, 3],
        tmp_path / "r.jsonl",
        log=lambda s: None,
        early_stop={"gsm8k/1"},  # q1 stops at loop 2 (first correct); q0 runs every loop
        before_answer=lambda: next(temps),
    )
    assert [(r["key"], r["loops"]) for r in records] == [
        ("gsm8k/0", 1), ("gsm8k/1", 1), ("gsm8k/0", 2), ("gsm8k/1", 2), ("gsm8k/0", 3)
    ]  # fmt: skip
    assert [r["gpu_temp_c"] for r in records] == [60, 61, 62, 63, 64]


def test_rejects_unsorted_loops(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ascending"):
        run_grid(load_config(), QUESTIONS, [2, 1], tmp_path / "r.jsonl")


def test_refuses_to_mix_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_mod, "LoopServerManager", fake_manager([]))
    out = tmp_path / "r.jsonl"
    cfg = load_config()
    run_grid(cfg, QUESTIONS, [1], out, log=lambda s: None)
    changed = dataclasses.replace(cfg, max_tokens=cfg.max_tokens // 2)
    with pytest.raises(RunnerError, match="other settings"):
        run_grid(changed, QUESTIONS, [1], out, log=lambda s: None)


def test_retries_after_server_errors_but_gives_up_without_progress() -> None:
    attempts, done = [], [0]

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) <= 2:
            done[0] += 1  # each failing attempt still saved one answer
            raise runner_mod.ClientError("server went away")
        return "finished"

    sleeps: list[float] = []
    assert run_with_retries(flaky, lambda: done[0], sleep=sleeps.append, log=lambda s: None) == (
        "finished"
    )
    assert sleeps == [120.0, 120.0]

    def broken() -> str:
        raise runner_mod.ServerError("model not found")

    sleeps.clear()
    with pytest.raises(runner_mod.ServerError):
        run_with_retries(broken, lambda: 0, retries=3, sleep=sleeps.append, log=lambda s: None)
    assert len(sleeps) == 2  # 3 failures in a row without progress: stop
