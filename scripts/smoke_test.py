"""Stage 1 smoke test: run Dory at each loop count and KV-cache mode.

For every (kv_mode, loops) pair this starts llama-server, sends one fixed question and
reports GPU memory, generation speed and the answer. Results are saved as JSON under
`<runs_dir>/smoke/`.

    python scripts/smoke_test.py                      # all loops, both KV modes
    python scripts/smoke_test.py --loops 1 4 --kv-modes per_loop
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from typing import Any

from dory_router.config import KV_CACHE_MODES, Config, load_config
from dory_router.server import LlamaServer

PROMPT = (
    "A shop sells pencils at 3 for $0.75. How much do 12 pencils cost? "
    "Put the final answer on the last line."
)


def gpu_mem_used_mib() -> int:
    """Total GPU memory in use right now (MiB), from nvidia-smi."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.splitlines()[0])


class PeakVram:
    """Samples GPU memory in a background thread; `.peak` holds the max seen (MiB)."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, gpu_mem_used_mib())
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PeakVram:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def chat(base_url: str, cfg: Config, max_tokens: int) -> dict[str, Any]:
    """Send PROMPT to the OpenAI-compatible endpoint and return the JSON response."""
    body = {
        "model": "dory",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_tokens": max_tokens,
        "seed": 0,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        result: dict[str, Any] = json.load(resp)
    return result


def run_one(cfg: Config, loops: int, kv_mode: str, max_tokens: int) -> dict[str, Any]:
    """Start the server for one setting, ask PROMPT once, and collect measurements."""
    baseline = gpu_mem_used_mib()
    with LlamaServer(cfg, loops=loops, kv_mode=kv_mode) as server:
        loaded = gpu_mem_used_mib()
        with PeakVram() as vram:
            t0 = time.perf_counter()
            resp = chat(server.base_url, cfg, max_tokens)
            wall_s = time.perf_counter() - t0
    msg = resp["choices"][0]["message"]
    timings = resp.get("timings", {})
    return {
        "loops": loops,
        "kv_mode": kv_mode,
        "vram_baseline_mib": baseline,
        "vram_loaded_mib": loaded,
        "vram_peak_mib": max(vram.peak, loaded),
        "vram_dory_peak_mib": max(vram.peak, loaded) - baseline,
        "output_tokens": timings.get("predicted_n"),
        "gen_tok_per_s": timings.get("predicted_per_second"),
        "prompt_tok_per_s": timings.get("prompt_per_second"),
        "wall_s": round(wall_s, 2),
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "reasoning": msg.get("reasoning_content") or "",
        "answer": msg.get("content") or "",
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows console
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--loops", type=int, nargs="+", default=list(cfg.loop_counts))
    parser.add_argument("--kv-modes", nargs="+", default=sorted(KV_CACHE_MODES))
    parser.add_argument("--max-tokens", type=int, default=cfg.max_tokens)
    args = parser.parse_args()

    out_dir = cfg.runs_dir / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"smoke-{datetime.now():%Y%m%d-%H%M%S}.json"

    results = []
    for kv_mode in args.kv_modes:
        for loops in args.loops:
            print(f"--- kv_mode={kv_mode} loops={loops} ---", flush=True)
            r = run_one(cfg, loops, kv_mode, args.max_tokens)
            results.append(r)
            # Save after every run so a late crash keeps the earlier measurements.
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(
                f"VRAM used by Dory (peak): {r['vram_dory_peak_mib']} MiB | "
                f"{r['output_tokens']} tokens at {r['gen_tok_per_s']:.1f} tok/s | "
                f"finish={r['finish_reason']}"
            )
            print("answer:", r["answer"].strip()[-300:] or "<empty>", flush=True)

    print(f"\n{'kv_mode':<10}{'loops':>6}{'VRAM MiB':>10}{'tokens':>8}{'tok/s':>8}{'wall s':>8}")
    for r in results:
        print(
            f"{r['kv_mode']:<10}{r['loops']:>6}{r['vram_dory_peak_mib']:>10}"
            f"{r['output_tokens']:>8}{r['gen_tok_per_s']:>8.1f}{r['wall_s']:>8}"
        )
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
