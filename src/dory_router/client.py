"""Client for llama-server's OpenAI-compatible chat API, with per-request measurements."""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from types import TracebackType
from typing import Any

from dory_router.config import Config
from dory_router.server import LlamaServer

THINK_END = "</think>"
# Worst case: 16384 tokens (Stage 7 re-check) at ~10 tok/s (4 loops) is ~27 min; leave headroom.
REQUEST_TIMEOUT_S = 3600


class ClientError(RuntimeError):
    """Raised when llama-server returns an error or an unexpected response."""


@dataclass(frozen=True)
class Completion:
    """One model answer plus everything we measure about it."""

    loops: int
    answer: str  # final answer (text after the reasoning)
    reasoning: str
    output_tokens: int  # all generated tokens: reasoning + answer
    reasoning_tokens: int  # tokens up to and including </think>
    finish_reason: str  # "stop" = finished, "length" = hit max_tokens
    latency_s: float  # wall-clock time for the whole request
    gen_tok_per_s: float | None  # llama-server's own generation speed
    mean_logprob: float | None  # mean log-prob over all generated tokens
    mean_logprob_answer: float | None  # mean log-prob over answer tokens only


def stable_seed(key: str) -> int:
    """Deterministic 31-bit seed from a string (Python's hash() changes per process)."""
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") & 0x7FFFFFFF


def summarize_logprobs(entries: list[dict[str, Any]]) -> tuple[float | None, float | None, int]:
    """Return (mean log-prob of all tokens, mean of answer tokens, number of reasoning tokens).

    `entries` is `choices[0].logprobs.content` from the API: one dict per generated token.
    Reasoning tokens are those up to and including the first `</think>` token; if there is
    none (e.g. cut off mid-reasoning) every token counts as reasoning.
    """
    values = [e["logprob"] for e in entries]
    tokens = [e["token"] for e in entries]
    n_reasoning = tokens.index(THINK_END) + 1 if THINK_END in tokens else len(tokens)
    # -inf/NaN can't be averaged meaningfully; llama.cpp should never emit them, but guard.
    finite = [v for v in values if math.isfinite(v)]
    answer = [v for v in values[n_reasoning:] if math.isfinite(v)]
    mean_all = sum(finite) / len(finite) if finite else None
    mean_answer = sum(answer) / len(answer) if answer else None
    return mean_all, mean_answer, n_reasoning


class DoryClient:
    """Sends chat requests to one running llama-server (whose loop count is fixed)."""

    def __init__(self, cfg: Config, base_url: str, loops: int) -> None:
        self.cfg = cfg
        self.base_url = base_url
        self.loops = loops

    def complete(self, prompt: str, seed: int) -> Completion:
        """Ask one question and return the answer with its measurements."""
        body = {
            "model": "dory",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "min_p": self.cfg.min_p,
            "max_tokens": self.cfg.max_tokens,
            "seed": seed,
            "logprobs": True,
        }
        t0 = time.perf_counter()
        resp = self._post("/v1/chat/completions", body)
        latency_s = time.perf_counter() - t0
        try:
            choice = resp["choices"][0]
            msg = choice["message"]
            output_tokens = int(resp["usage"]["completion_tokens"])
        except (KeyError, IndexError, TypeError) as e:
            raise ClientError(f"unexpected response shape: {str(resp)[:300]}") from e
        entries = (choice.get("logprobs") or {}).get("content") or []
        mean_all, mean_answer, n_reasoning = summarize_logprobs(entries)
        return Completion(
            loops=self.loops,
            answer=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            output_tokens=output_tokens,
            reasoning_tokens=n_reasoning,
            finish_reason=choice.get("finish_reason") or "",
            latency_s=round(latency_s, 3),
            gen_tok_per_s=resp.get("timings", {}).get("predicted_per_second"),
            mean_logprob=mean_all,
            mean_logprob_answer=mean_answer,
        )

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST JSON and return the parsed JSON reply, raising ClientError on failure."""
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
                result: dict[str, Any] = json.load(resp)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise ClientError(f"llama-server returned HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise ClientError(f"request to {self.base_url} failed: {e}") from None
        return result


class LoopServerManager:
    """Keeps one llama-server running and restarts it whenever a new loop count is needed.

    The loop count is fixed when llama-server loads the model, so switching loops means
    a restart (~10-20 s). Callers should group work by loop count to restart rarely.

        with LoopServerManager(cfg) as manager:
            for loops in (1, 2):
                client = manager.client(loops)
                print(client.complete("What is 2+2?", seed=0).answer)
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._server: LlamaServer | None = None

    def client(self, loops: int) -> DoryClient:
        """Return a client for `loops`, (re)starting llama-server if needed."""
        if self._server is None or self._server.loops != loops:
            self.close()
            server = LlamaServer(self.cfg, loops=loops)
            server.start()
            self._server = server
        return DoryClient(self.cfg, self._server.base_url, loops)

    def close(self) -> None:
        """Stop the running server, if any."""
        if self._server is not None:
            self._server.stop()
            self._server = None

    def __enter__(self) -> LoopServerManager:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
