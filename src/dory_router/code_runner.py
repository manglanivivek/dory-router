"""Run model-written HumanEval code against its unit tests, with damage limits.

This is NOT a real sandbox (that needs a VM or container, which this setup doesn't have).
It limits the damage of a buggy or hostile answer:
- a separate Python process, killed with its whole process tree after a timeout;
- Python isolated mode (-I): no PYTHON* env vars, no user site-packages, no script dir;
- an empty temporary working directory, deleted afterwards;
- a stripped environment, so tokens and secrets in your env vars are not visible;
- sockets disabled inside the program (a deterrent: code could undo it on purpose);
- stdin closed, stdout discarded, only the last bit of stderr kept.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_S = 10.0
STDERR_TAIL = 2000
# Written to stderr only after check() returns. Exit code 0 alone is not enough: model code
# runs before the tests, and a stray unittest.main() or sys.exit(0) would exit 0 early.
PASS_MARKER = "__DORY_TESTS_PASSED__"

# Prepended to every program. Blocks the usual ways to open a network connection.
NETWORK_GUARD = """\
import socket as _socket
def _no_network(*args, **kwargs):
    raise OSError("network access is disabled in the grader")
_socket.socket = _no_network
_socket.create_connection = _no_network
_socket.getaddrinfo = _no_network
del _socket
"""

_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class RunResult:
    """Outcome of running one program."""

    passed: bool
    timed_out: bool
    returncode: int | None
    stderr_tail: str


def extract_code(answer: str) -> str | None:
    """Return the last fenced code block in the answer, or None if there is none."""
    blocks = _FENCE.findall(answer)
    return blocks[-1] if blocks else None


def build_program(code_prompt: str, code: str, tests: str, entry_point: str) -> str:
    """Prompt (for its imports and helpers) + model code + tests + the call that runs them.

    The model is asked for the whole function, so its definition replaces the stub from
    the prompt (a stub with only a docstring is valid Python).
    """
    return (
        f"{NETWORK_GUARD}\n{code_prompt}\n\n{code}\n\n{tests}\n\ncheck({entry_point})\n"
        f"import sys as _sys\n_sys.stderr.write('\\n{PASS_MARKER}\\n')\n"
    )


def _minimal_env(workdir: str) -> dict[str, str]:
    """Only what Python needs to start; temp files land in the throwaway directory."""
    env = {"PYTHONIOENCODING": "utf-8", "TEMP": workdir, "TMP": workdir, "TMPDIR": workdir}
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]  # Windows Python can't start without it
    return env


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill the process and anything it started."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        os.killpg(proc.pid, signal.SIGKILL)  # the child leads its own process group
    proc.wait()


def run_program(source: str, timeout_s: float = TIMEOUT_S) -> RunResult:
    """Run `source` as a script in a throwaway directory; passed = exit code 0 in time."""
    with tempfile.TemporaryDirectory(prefix="dory-he-", ignore_cleanup_errors=True) as tmp:
        script = Path(tmp) / "program.py"
        script.write_text(source, encoding="utf-8")
        stderr_path = Path(tmp) / "stderr.txt"
        # shortcut: stderr goes to a file without a size cap; a program printing gigabytes in
        # 10 s could fill the disk. Fine for HumanEval-style answers.
        with stderr_path.open("wb") as err:
            proc = subprocess.Popen(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                env=_minimal_env(tmp),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err,
                start_new_session=os.name != "nt",
            )
            try:
                returncode: int | None = proc.wait(timeout=timeout_s)
                timed_out = False
            except subprocess.TimeoutExpired:
                _kill_tree(proc)
                returncode, timed_out = None, True
        tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-STDERR_TAIL:]
    return RunResult(returncode == 0 and PASS_MARKER in tail, timed_out, returncode, tail)
