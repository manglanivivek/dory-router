"""Ask Dory one question at one or more loop counts and print what was measured.

python scripts/ask.py "What is 17*23?"                 # loops from config (1-4)
python scripts/ask.py "What is 17*23?" --loops 1 4 --seed 3
"""

from __future__ import annotations

import argparse
import sys

from dory_router.client import LoopServerManager
from dory_router.config import load_config


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows console
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--loops", type=int, nargs="+", default=list(cfg.loop_counts))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with LoopServerManager(cfg) as manager:
        for loops in args.loops:
            c = manager.client(loops).complete(args.question, seed=args.seed)
            logprob = "n/a" if c.mean_logprob is None else f"{c.mean_logprob:.3f}"
            print(
                f"loops={c.loops} | {c.output_tokens} tokens ({c.reasoning_tokens} reasoning) | "
                f"{c.latency_s:.1f}s | mean logprob {logprob} | finish={c.finish_reason}"
            )
            print(f"  answer: {c.answer.strip()[-300:] or '<empty>'}", flush=True)


if __name__ == "__main__":
    main()
