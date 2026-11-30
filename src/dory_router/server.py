"""Start, health-check and stop a llama-server running Dory at a chosen loop count."""

from __future__ import annotations

import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import TracebackType

from dory_router.config import KV_CACHE_MODES, SUPPORTED_LOOPS, Config


class ServerError(RuntimeError):
    """Raised when llama-server cannot be started or never becomes healthy."""


def build_command(cfg: Config, loops: int, kv_mode: str) -> list[str]:
    """Return the llama-server command line for `loops` and `kv_mode`.

    Flags follow the tested configuration on the Dory GGUF model card; the loop count
    and KV-cache mode are set by overriding the GGUF metadata keys.
    """
    if loops not in SUPPORTED_LOOPS:
        raise ValueError(f"loops must be one of {sorted(SUPPORTED_LOOPS)}, got {loops}")
    if kv_mode not in KV_CACHE_MODES:
        raise ValueError(f"kv_mode must be one of {sorted(KV_CACHE_MODES)}, got {kv_mode!r}")
    # fmt: off
    return [
        str(cfg.server_exe),
        "-m", str(cfg.model_path),
        "--alias", "dory",
        "--host", cfg.host,
        "--port", str(cfg.port),
        "-ngl", "999",
        "--ctx-size", str(cfg.ctx_size),
        "--parallel", "1",
        "--batch-size", "512", "--ubatch-size", "512",
        "--cache-type-k", "f16", "--cache-type-v", "f16",
        "--flash-attn", "off",
        "--no-context-shift",
        "--jinja", "--reasoning", "on",
        "--temp", str(cfg.temperature), "--top-p", str(cfg.top_p),
        "--top-k", str(cfg.top_k), "--min-p", str(cfg.min_p), "--repeat-penalty", "1",
        "--override-kv",
        f"dory.num_loops=int:{loops},dory.recurrent_kv_cache_mode=str:{kv_mode}",
    ]
    # fmt: on


def wait_until_healthy(
    base_url: str, timeout_s: float, process: subprocess.Popen[bytes] | None = None
) -> None:
    """Poll `{base_url}/health` until it returns 200.

    llama-server answers 503 while the model is loading. Raises ServerError if the
    process exits first or `timeout_s` passes.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise ServerError(f"llama-server exited early with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass  # not listening yet, or 503 while loading
        time.sleep(0.5)
    raise ServerError(f"llama-server not healthy after {timeout_s:.0f}s")


class LlamaServer:
    """Context manager that runs llama-server for one loop count, then stops it.

    Usage:
        with LlamaServer(cfg, loops=2) as server:
            ...  # send requests to server.base_url
    """

    def __init__(
        self, cfg: Config, loops: int, kv_mode: str | None = None, startup_timeout_s: float = 180
    ) -> None:
        self.cfg = cfg
        self.loops = loops
        self.kv_mode = kv_mode or cfg.kv_cache_mode
        self.startup_timeout_s = startup_timeout_s
        self.base_url = f"http://{cfg.host}:{cfg.port}"
        self.log_path: Path = cfg.runs_dir / "logs" / f"server-loops{loops}-{self.kv_mode}.log"
        self._process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        """Launch llama-server and block until it is healthy."""
        for label, path in (("server exe", self.cfg.server_exe), ("model", self.cfg.model_path)):
            if not path.is_file():
                raise ServerError(f"{label} not found: {path} (check config/default.toml)")
        # An old server on this port would answer /health and we would silently measure
        # the wrong loop count, so refuse to start instead.
        with socket.socket() as s:
            if s.connect_ex((self.cfg.host, self.cfg.port)) == 0:
                raise ServerError(
                    f"port {self.cfg.port} is already in use (an old llama-server?). Stop it first."
                )
        cmd = build_command(self.cfg, self.loops, self.kv_mode)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("wb") as log:
            self._process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_healthy(self.base_url, self.startup_timeout_s, self._process)
        except ServerError as e:
            self.stop()
            raise ServerError(f"{e}. See log: {self.log_path}") from None

    def stop(self) -> None:
        """Terminate the server (kill it if it does not exit within 15 s)."""
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process = None

    def __enter__(self) -> LlamaServer:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
