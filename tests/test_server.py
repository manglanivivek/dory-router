"""Tests for the llama-server launcher (no GPU or real server needed)."""

import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from dory_router.config import load_config
from dory_router.server import LlamaServer, ServerError, build_command, wait_until_healthy


def test_build_command_sets_loop_override() -> None:
    cmd = build_command(load_config(), loops=3, kv_mode="last_loop")
    override = cmd[cmd.index("--override-kv") + 1]
    assert override == "dory.num_loops=int:3,dory.recurrent_kv_cache_mode=str:last_loop"
    assert cmd[cmd.index("--reasoning") + 1] == "on"


@pytest.mark.parametrize(("loops", "kv_mode"), [(0, "per_loop"), (5, "per_loop"), (2, "bad")])
def test_build_command_rejects_bad_values(loops: int, kv_mode: str) -> None:
    with pytest.raises(ValueError):
        build_command(load_config(), loops=loops, kv_mode=kv_mode)


@pytest.fixture
def fake_health() -> Iterator[str]:
    """A tiny HTTP server whose /health returns 503 twice (loading), then 200."""
    calls = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            calls["n"] += 1
            self.send_response(200 if calls["n"] > 2 else 503)
            self.end_headers()

        def log_message(self, *args: object) -> None:  # keep test output quiet
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_wait_until_healthy_waits_through_503(fake_health: str) -> None:
    wait_until_healthy(fake_health, timeout_s=10)  # returns without raising


def test_wait_until_healthy_times_out() -> None:
    with pytest.raises(ServerError, match="not healthy"):
        wait_until_healthy("http://127.0.0.1:9", timeout_s=1)  # nothing listens on port 9


def test_wait_until_healthy_detects_early_exit() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    proc.wait()
    with pytest.raises(ServerError, match="exited early with code 3"):
        wait_until_healthy("http://127.0.0.1:9", timeout_s=10, process=proc)


def test_start_refuses_busy_port(tmp_path: Path, fake_health: str) -> None:
    port = int(fake_health.rsplit(":", 1)[1])
    exe = tmp_path / "llama-server.exe"
    exe.touch()
    model = tmp_path / "dory.gguf"
    model.touch()
    cfg = replace(load_config(), server_exe=exe, model_path=model, port=port, runs_dir=tmp_path)
    with pytest.raises(ServerError, match="already in use"):
        LlamaServer(cfg, loops=1).start()


def test_start_reports_missing_exe(tmp_path: Path) -> None:
    cfg = replace(load_config(), server_exe=tmp_path / "nope.exe", runs_dir=tmp_path)
    with pytest.raises(ServerError, match="server exe not found"):
        LlamaServer(cfg, loops=1).start()
