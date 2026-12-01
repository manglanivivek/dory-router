"""Tests for the chat client and loop-switching server manager (no GPU needed)."""

import json
import math
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

import dory_router.client as client_mod
from dory_router.client import (
    ClientError,
    DoryClient,
    LoopServerManager,
    stable_seed,
    summarize_logprobs,
)
from dory_router.config import load_config


def lp(token: str, logprob: float) -> dict[str, Any]:
    return {"token": token, "logprob": logprob}


def test_summarize_logprobs_splits_at_think_end() -> None:
    entries = [lp("Let", -1.0), lp("me", -3.0), lp("</think>", 0.0), lp("42", -0.5)]
    mean_all, mean_answer, n_reasoning = summarize_logprobs(entries)
    assert n_reasoning == 3
    assert mean_all == pytest.approx(-4.5 / 4)
    assert mean_answer == pytest.approx(-0.5)


def test_summarize_logprobs_cut_off_mid_reasoning() -> None:
    mean_all, mean_answer, n_reasoning = summarize_logprobs([lp("Let", -1.0), lp("me", -2.0)])
    assert (mean_all, mean_answer, n_reasoning) == (pytest.approx(-1.5), None, 2)


def test_summarize_logprobs_empty_and_nonfinite() -> None:
    assert summarize_logprobs([]) == (None, None, 0)
    mean_all, _, _ = summarize_logprobs([lp("a", -math.inf), lp("b", -2.0)])
    assert mean_all == pytest.approx(-2.0)


def test_stable_seed_is_deterministic_and_31_bit() -> None:
    assert stable_seed("gsm8k/17") == stable_seed("gsm8k/17")
    assert stable_seed("gsm8k/17") != stable_seed("gsm8k/18")
    assert 0 <= stable_seed("x") < 2**31


CANNED = {
    "choices": [
        {
            "finish_reason": "stop",
            "message": {"content": "391", "reasoning_content": "17*23..."},
            "logprobs": {"content": [lp("17", -1.0), lp("</think>", 0.0), lp("391", -0.2)]},
        }
    ],
    "usage": {"completion_tokens": 3},
    "timings": {"predicted_per_second": 27.5},
}


@pytest.fixture
def fake_api() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Fake chat endpoint: records request bodies; prompt 'boom' gets HTTP 500."""
    received: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            fail = body["messages"][0]["content"] == "boom"
            payload = b"server exploded" if fail else json.dumps(CANNED).encode()
            self.send_response(500 if fail else 200)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", received
    httpd.shutdown()


def test_complete_sends_settings_and_parses_reply(
    fake_api: tuple[str, list[dict[str, Any]]],
) -> None:
    url, received = fake_api
    cfg = load_config()
    c = DoryClient(cfg, url, loops=2).complete("What is 17*23?", seed=7)
    body = received[0]
    assert body["seed"] == 7 and body["logprobs"] is True
    assert body["max_tokens"] == cfg.max_tokens and body["temperature"] == cfg.temperature
    assert (c.loops, c.answer, c.output_tokens, c.reasoning_tokens) == (2, "391", 3, 2)
    assert c.finish_reason == "stop" and c.gen_tok_per_s == 27.5
    assert c.mean_logprob_answer == pytest.approx(-0.2)


def test_complete_raises_client_error_on_http_error(
    fake_api: tuple[str, list[dict[str, Any]]],
) -> None:
    url, _ = fake_api
    with pytest.raises(ClientError, match="HTTP 500: server exploded"):
        DoryClient(load_config(), url, loops=1).complete("boom", seed=0)


class FakeServer:
    """Stands in for LlamaServer; records start/stop events."""

    events: list[str] = []

    def __init__(self, cfg: object, loops: int) -> None:
        self.loops = loops
        self.base_url = "http://fake"

    def start(self) -> None:
        FakeServer.events.append(f"start{self.loops}")

    def stop(self) -> None:
        FakeServer.events.append(f"stop{self.loops}")


def test_manager_restarts_only_when_loops_change(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeServer.events = []
    monkeypatch.setattr(client_mod, "LlamaServer", FakeServer)
    with LoopServerManager(load_config()) as manager:
        assert manager.client(1).loops == 1
        manager.client(1)  # same loops: no restart
        manager.client(4)
    assert FakeServer.events == ["start1", "stop1", "start4", "stop4"]
