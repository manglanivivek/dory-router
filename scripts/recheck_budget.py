"""Stage 7: re-run cut-off test answers with a bigger token budget (GPU, hours).

python scripts/recheck_budget.py                     # loops 1 and 4, 16384 tokens
python scripts/recheck_budget.py --max-tokens 16384 --loops 1 4

Stage 4 answers that hit the 8,192-token cap count as wrong. This re-asks exactly those test
questions (same prompt, same per-question seed, same sampling) with a bigger cap, to check
whether the Stage 6 result holds under a bigger budget. Loops 1 and 4 are what the cascade vs
always-4 comparison needs. Answers that finished under 8,192 tokens are not re-run: they are
assumed to come out the same with the same seed. That is only mostly true: evaluate.py reports
how many re-runs start like the original (30 of 33 matched the first 2,000 characters).

Resumable, with the same work/rest breaks and heat guard as Stage 4. Answers go to
runs/recheck-<N>/answers.jsonl (git-ignored); Stage 7's evaluation reads them from there.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys

from dory_router.config import REPO_ROOT, load_config
from dory_router.data import DATASETS, load_questions
from dory_router.evaluation import cut_off_keys
from dory_router.pacing import Pacer
from dory_router.runner import load_records, run_grid, run_with_retries

PROMPT_ROOM = 4096  # context left for the prompt, as in the 8192 / 12288 setup


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--loops", type=int, nargs="+", default=[1, 4])
    args = parser.parse_args()
    base = load_config()
    if args.max_tokens <= base.max_tokens:
        parser.error(f"--max-tokens must be above the original {base.max_tokens}")
    cfg = dataclasses.replace(
        base, max_tokens=args.max_tokens, ctx_size=args.max_tokens + PROMPT_ROOM
    )

    test = json.loads((REPO_ROOT / "results" / "stage4-splits.json").read_text("utf-8"))
    test_keys = set(test["splits"]["test"])
    original = load_records(base.runs_dir / "labels" / "answers.jsonl")
    todo = cut_off_keys(original, test_keys, args.loops)
    by_key = {q.key: q for name in DATASETS for q in load_questions(name, cfg.raw_data_dir)}
    out = cfg.runs_dir / f"recheck-{args.max_tokens}" / "answers.jsonl"
    print({n: len(ks) for n, ks in todo.items()}, "cut-off answers to re-run ->", out)

    pacer = Pacer(cfg.work_s, cfg.rest_s, cfg.pause_at_c, cfg.resume_at_c)
    for loops, keys in todo.items():
        questions = [by_key[k] for k in keys]
        run_with_retries(
            functools.partial(
                run_grid, cfg, questions, [loops], out, before_answer=pacer.before_answer
            ),
            progress=lambda: len(load_records(out)),
        )
    records = load_records(out)
    for loops in todo:
        mine = [r for r in records if r["loops"] == loops]
        still = sum(r["finish_reason"] == "length" for r in mine)
        right = sum(r["correct"] for r in mine)
        print(f"loops={loops}: {len(mine)} re-run, {right} now correct, {still} still cut off")


if __name__ == "__main__":
    main()
