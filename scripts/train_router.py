"""Stage 6: train the routers on train+val, then score them once on the test split (no GPU).

python scripts/train_router.py

Three routers, each tuned by cross-validation on the 500 train+val questions (the cheapest
setting within [router] max_accuracy_drop_pts of always-max, estimated) and scored on test:
- text:     question text + length decides loop 1 or escalate;
- cascade:  run loop 1, escalate if the answer reaches N tokens;
- combined: questions that look hard go straight up, the rest through the cascade.
Accuracy and compute on test come from the real saved answers. Writes results/stage6-router.json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from typing import Any

from sklearn.metrics import roc_auc_score

from dory_router.baselines import Grid, baselines, build_grid
from dory_router.config import REPO_ROOT, load_config
from dory_router.data import DATASETS, load_questions
from dory_router.router import (
    Setting,
    choose_setting,
    estimated_table,
    make_model,
    needs_more,
    oof_probabilities,
    simulate,
)
from dory_router.runner import load_records, regrade

RESULTS = REPO_ROOT / "results"
ROUTERS = {"text": (True, False), "cascade": (False, True), "combined": (True, True)}


def row(result: dict[str, Any], full_compute: float) -> dict[str, Any]:
    """Readable numbers for one router."""
    out = {
        "correct": result["correct"],
        "n": result["n"],
        "accuracy_pct": round(100 * result["accuracy"], 1),
        "compute_pct_of_max": round(100 * result["compute"] / full_compute, 1),
        "gpu_hours": round(result["latency_s"] / 3600, 2),
        "cutoffs": result["cutoffs"],
    }
    if "escalated" in result:
        out["escalated"] = result["escalated"]
    return out


def describe(s: Setting) -> dict[str, Any]:
    """A setting as JSON (None = that signal is off)."""
    return {
        "escalate_to": s.escalate_to,
        "text_threshold": None if s.threshold is None else round(s.threshold, 4),
        "abort_at_tokens": s.abort_at,
    }


def monotone_breaks(grid: Grid, loop_counts: list[int]) -> int:
    """Test questions right at some loop count but wrong at a higher one (checks the
    tuning assumption that a correct answer stays correct with more loops)."""
    return sum(
        any(
            by[a]["correct"] and not by[b]["correct"]
            for a in loop_counts
            for b in loop_counts
            if b > a
        )
        for by in grid.values()
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[union-attr]
    cfg = load_config()
    loops = sorted(cfg.loop_counts)
    splits = json.loads((RESULTS / "stage4-splits.json").read_text(encoding="utf-8"))["splits"]
    labels = json.loads((RESULTS / "stage4-labels.json").read_text(encoding="utf-8"))["labels"]
    by_key = {q.key: q for name in DATASETS for q in load_questions(name, cfg.raw_data_dir)}
    answers = load_records(cfg.runs_dir / "labels" / "answers.jsonl")

    # 1. tune on train+val: out-of-fold text probabilities + estimated answers per loop count
    fit_keys = splits["train"] + splits["val"]
    texts = [by_key[k].prompt for k in fit_keys]
    fit_labels = [labels[k] for k in fit_keys]
    y = needs_more(fit_labels)
    known: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in answers:
        known[r["key"]][r["loops"]] = r
    fit_tables = [estimated_table(labels[k], known[k], loops) for k in fit_keys]
    probs = oof_probabilities(texts, y, cfg.cv_folds, cfg.subset_seed).tolist()
    settings = {
        name: choose_setting(
            probs, fit_tables, loops, cfg.max_accuracy_drop_pts, use_text=t, use_cascade=c
        )
        for name, (t, c) in ROUTERS.items()
    }
    full_fit = simulate(probs, fit_tables, Setting(max(loops), threshold=0.0))["compute"]

    # 2. final text model on all 500 routes the test questions
    model = make_model().fit(texts, y)
    test = splits["test"]
    test_probs = model.predict_proba([by_key[k].prompt for k in test])[:, 1].tolist()

    # 3. score with real answers (regrade only test: HumanEval grading runs model code)
    in_test = set(test)
    grid = build_grid(
        regrade([r for r in answers if r["key"] in in_test], list(by_key.values())), test, loops
    )
    test_tables = [grid[k] for k in test]
    table = baselines(grid, loops)
    full = table[f"always-{max(loops)}"]["compute"]
    rows = {
        **{name: row(simulate(test_probs, test_tables, s), full) for name, s in settings.items()},
        **{name: row(r, full) for name, r in table.items()},
    }
    estimates = {
        name: row(simulate(probs, fit_tables, s), full_fit) for name, s in settings.items()
    }
    breaks = monotone_breaks(grid, loops)

    out = {
        "text_features": "question text (TF-IDF words, 1-2 grams) + log length",
        "text_target": "needs more than loop 1 (unsolved counts as yes)",
        "text_cv_auc_train_val": round(float(roc_auc_score(y, probs)), 3),
        "max_accuracy_drop_pts": cfg.max_accuracy_drop_pts,
        "settings": {name: describe(s) for name, s in settings.items()},
        "cv_estimate_train_val": estimates,
        "test": rows,
        "test_monotone_breaks": breaks,
        "command": "python scripts/train_router.py",
    }
    path = RESULTS / "stage6-router.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    print(f"text model cv AUC (train+val): {out['text_cv_auc_train_val']}")
    for name, s in settings.items():
        e = estimates[name]
        print(f"{name:<9} {describe(s)}  cv: {e['correct']}/{e['n']}, {e['compute_pct_of_max']}%")
    print(f"\n  {'router':<9} {'correct':>8} {'acc%':>6} {'compute%':>9} {'GPU h':>6} {'cut':>5}")
    for name, r in rows.items():
        print(
            f"  {name:<9} {r['correct']:>4}/{r['n']:<3} {r['accuracy_pct']:>6} "
            f"{r['compute_pct_of_max']:>9} {r['gpu_hours']:>6} {r['cutoffs']:>5}"
            + (f"  escalated {r['escalated']}" if "escalated" in r else "")
        )
    print(f"\ntest questions right at a loop but wrong at a higher one: {breaks}")
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
