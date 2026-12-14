"""The router: decide per question whether loop 1 is enough, using two signals.

1. Text: a classifier reads the question (TF-IDF word patterns + length) and estimates
   P(needs more than loop 1). Unsolved questions count as "needs more" ("not sure, try 4").
   At or above `threshold`, the question goes straight to `escalate_to`.
2. Length cascade: otherwise loop 1 runs; if its answer reaches `abort_at` tokens, it is
   stopped there and the question is redone at `escalate_to`. Most loop-1 failures are
   answers that run past the token limit, and the aborted tokens still count as compute.

Either signal can be switched off (threshold or abort_at = None). Settings are tuned with
cross-validation on train+val; the test split is only used for the final score.

Train/val questions were run with early-stop, so their answers above the label are unknown.
For tuning they are *estimated*: correct (a correct answer is assumed to stay correct with more
loops) and as long as the answer at the label loop. Test numbers use real answers only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from dory_router.labels import Label

Answer = Mapping[str, Any]  # needs: correct, output_tokens, latency_s, finish_reason
Table = Mapping[int, Answer]  # loop count -> answer, for one question


@dataclass(frozen=True)
class Setting:
    """A routing rule; see the module docstring. None switches a signal off."""

    escalate_to: int
    threshold: float | None = None
    abort_at: int | None = None


def log_length(texts: Sequence[str]) -> npt.NDArray[np.float64]:
    """One feature per text: log of its length in characters."""
    return np.array([[math.log1p(len(t))] for t in texts])


def make_model() -> Pipeline:
    """TF-IDF words + scaled length -> logistic regression (class-balanced)."""
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        make_pipeline(FunctionTransformer(log_length), StandardScaler()),
    )
    return make_pipeline(features, LogisticRegression(class_weight="balanced", max_iter=1000))


def needs_more(labels: Sequence[Label]) -> npt.NDArray[np.bool_]:
    """Training target: True unless loop 1 was correct."""
    if "pending" in labels:
        raise ValueError("labels still pending: finish the Stage 4 run first")
    return np.array([label != 1 for label in labels])


def oof_probabilities(
    texts: Sequence[str], y: npt.NDArray[np.bool_], folds: int, seed: int
) -> npt.NDArray[np.float64]:
    """P(needs more) for every question from a model that never saw it (k-fold)."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    probs = cross_val_predict(make_model(), list(texts), y, cv=cv, method="predict_proba")
    return np.asarray(probs[:, 1])


def estimated_table(label: Label, known: Table, loop_counts: Iterable[int]) -> dict[int, Answer]:
    """Answers at every loop count for an early-stop question; missing ones (above the
    label) are filled in as correct, with the label answer's tokens and time."""
    if not isinstance(label, int):  # unsolved: every loop count was run
        return dict(known)
    at_label = known[label]
    return {
        n: known[n]
        if n in known
        else {
            "correct": True,
            "output_tokens": at_label["output_tokens"],
            "latency_s": at_label["latency_s"] * n / label,
            "finish_reason": at_label["finish_reason"],
        }
        for n in loop_counts
    }


def run_one(p: float, table: Table, s: Setting) -> tuple[Answer, int, float, bool]:
    """(final answer, loop-tokens spent, seconds, escalated?) for one question."""
    up = table[s.escalate_to]
    up_cost = s.escalate_to * int(up["output_tokens"])
    if s.threshold is not None and p >= s.threshold:
        return up, up_cost, float(up["latency_s"]), True
    one = table[1]
    tokens = int(one["output_tokens"])
    if s.abort_at is not None and tokens >= s.abort_at:
        spent_s = float(one["latency_s"]) * s.abort_at / tokens
        return up, s.abort_at + up_cost, spent_s + float(up["latency_s"]), True
    return one, tokens, float(one["latency_s"]), False


def simulate(probs: Sequence[float], tables: Sequence[Table], s: Setting) -> dict[str, Any]:
    """Score a setting over many questions (same fields as baselines.evaluate)."""
    runs = [run_one(p, t, s) for p, t in zip(probs, tables, strict=True)]
    correct = sum(bool(a["correct"]) for a, *_ in runs)
    return {
        "n": len(runs),
        "correct": correct,
        "accuracy": correct / len(runs),
        "compute": sum(c for _, c, _, _ in runs),
        "latency_s": sum(sec for _, _, sec, _ in runs),
        "cutoffs": sum(a["finish_reason"] == "length" for a, *_ in runs),
        "escalated": sum(e for *_, e in runs),
    }


def choose_setting(
    probs: Sequence[float],
    tables: Sequence[Table],
    loop_counts: Sequence[int],
    max_drop_pts: float,
    *,
    use_text: bool,
    use_cascade: bool,
) -> Setting:
    """Cheapest setting whose accuracy is within `max_drop_pts` of always-max-loops."""
    top = max(loop_counts)
    target = sum(bool(t[top]["correct"]) for t in tables) - max_drop_pts / 100 * len(tables)
    thresholds: list[float | None] = [None]
    if use_text:
        thresholds += [float(q) for q in np.quantile(probs, np.linspace(0, 1, 101))]
    aborts: list[int | None] = [None]
    if use_cascade:
        aborts += list(range(1024, 8193, 512))
    best: tuple[float, int, Setting] | None = None  # (compute, -correct, setting)
    for up in sorted(set(loop_counts) - {1}):
        for t in thresholds:
            for a in aborts:
                s = Setting(up, t, a)
                r = simulate(probs, tables, s)
                key = (r["compute"], -r["correct"])
                if r["correct"] >= target and (best is None or key < best[:2]):
                    best = (*key, s)
    if best is None:
        raise ValueError("no setting reaches the accuracy target; raise max_accuracy_drop_pts")
    return best[2]
