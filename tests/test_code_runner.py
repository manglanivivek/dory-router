"""Tests for running HumanEval code: pass/fail, timeouts and the damage limits."""

import os
import time

import pytest

from dory_router.code_runner import NETWORK_GUARD, extract_code, run_program
from dory_router.data import Question
from dory_router.grading import grade_code

PROMPT = 'def add(a: int, b: int) -> int:\n    """Add two numbers."""\n'
TESTS = "def check(candidate):\n    assert candidate(2, 3) == 5\n"


def he_question() -> Question:
    return Question(
        "humaneval",
        "HumanEval/0",
        "p",
        TESTS,
        meta={"entry_point": "add", "code_prompt": PROMPT},
    )


def test_extract_code_takes_last_block() -> None:
    answer = "```python\nx = 1\n```\ntext\n```py\ny = 2\n```"
    assert extract_code(answer) == "y = 2\n"
    assert extract_code("```\nz = 3\n```") == "z = 3\n"
    assert extract_code("no code") is None


def test_correct_code_passes() -> None:
    answer = "```python\ndef add(a, b):\n    return a + b\n```"
    g = grade_code(answer, he_question())
    assert (g.correct, g.method) == (True, "tests")


def test_wrong_code_fails() -> None:
    g = grade_code("```python\ndef add(a, b):\n    return a - b\n```", he_question())
    assert (g.correct, g.method) == (False, "tests")


def test_missing_code_fails() -> None:
    assert grade_code("I think it's a + b", he_question()).method == "no_code"


def test_infinite_loop_times_out() -> None:
    start = time.monotonic()
    result = run_program("while True:\n    pass\n", timeout_s=1.0)
    assert result.timed_out and not result.passed
    assert time.monotonic() - start < 10


def test_child_processes_are_killed_too() -> None:
    # The program starts a grandchild that would run forever; the tree kill must stop it,
    # otherwise the call would not return promptly.
    source = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "time.sleep(60)\n"
    )
    start = time.monotonic()
    assert run_program(source, timeout_s=2.0).timed_out
    assert time.monotonic() - start < 15


def test_network_is_blocked() -> None:
    source = NETWORK_GUARD + "import socket\nsocket.create_connection(('1.1.1.1', 80))\n"
    result = run_program(source, timeout_s=5.0)
    assert not result.passed
    assert "network access is disabled" in result.stderr_tail


def test_secrets_in_environment_are_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "super-secret")
    result = run_program("import os, sys\nsys.exit(1 if 'HF_TOKEN' in os.environ else 0)\n")
    assert result.returncode == 0


def test_runs_in_throwaway_directory() -> None:
    here = os.getcwd()
    source = f"import os, sys\nsys.exit(0 if os.getcwd() != {here!r} else 1)\n"
    assert run_program(source).returncode == 0


@pytest.mark.parametrize(
    "early_exit",
    ["import unittest\nunittest.main()", "import sys\nsys.exit(0)", "import os\nos._exit(0)"],
)
def test_exiting_before_the_tests_is_not_a_pass(early_exit: str) -> None:
    # Wrong function + an early clean exit: the tests never run, so this must fail.
    answer = f"```python\ndef add(a, b):\n    return 0\n{early_exit}\n```"
    assert not grade_code(answer, he_question()).correct
