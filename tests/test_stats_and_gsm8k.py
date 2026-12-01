"""Unit tests for v0.2.0 bootstrap 95% CI stats and 50-item GSM8K-style reasoning suite."""

from __future__ import annotations

import pytest

from stylebench.stats import DEFAULT_SEEDS, aggregate_seed_runs, bootstrap_ci
from stylebench.train.reasoning_eval import (
    EXTENDED_REASONING_SUITE,
    RECOMMENDED_MAX_NEW_TOKENS,
    check_reasoning_answer,
    score_reasoning_batch,
)


def test_bootstrap_ci_deterministic_and_bounded() -> None:
    vals = [0.28, 0.31, 0.29, 0.35, 0.30, 0.33, 0.27, 0.32]
    ci1 = bootstrap_ci(vals, n_resamples=1000, seed=42)
    ci2 = bootstrap_ci(vals, n_resamples=1000, seed=42)
    assert ci1 == ci2
    assert ci1.lower <= ci1.mean <= ci1.upper

    const_ci = bootstrap_ci([0.5, 0.5, 0.5])
    assert const_ci.lower == const_ci.mean == const_ci.upper == 0.5


def test_aggregate_seed_runs_across_three_seeds() -> None:
    assert len(DEFAULT_SEEDS) == 3
    runs = [
        {"cv_burstiness": 0.34, "cliche_per_1k": 0.90},
        {"cv_burstiness": 0.37, "cliche_per_1k": 0.75},
        {"cv_burstiness": 0.36, "cliche_per_1k": 0.80},
    ]
    agg = aggregate_seed_runs(runs, n_resamples=500)
    assert set(agg.keys()) == {"cliche_per_1k", "cv_burstiness"}
    assert "0.357 [" in agg["cv_burstiness"].format_ci()


def test_extended_50_item_gsm8k_suite_and_hash_extraction() -> None:
    assert RECOMMENDED_MAX_NEW_TOKENS == 128
    assert len(EXTENDED_REASONING_SUITE) == 50
    assert len({q.id for q in EXTENDED_REASONING_SUITE}) == 50

    assert check_reasoning_answer("Step 1: 17 * 24 = 408.\n#### 408", "408") is True
    assert check_reasoning_answer("#### 999\nWait actually 408", "999") is True

    perfect = {q.id: f"#### {q.expected_answer}" for q in EXTENDED_REASONING_SUITE}
    report = score_reasoning_batch(perfect, suite=EXTENDED_REASONING_SUITE)
    assert report["correct"] == 50
    assert report["total"] == 50
    assert report["accuracy"] == 1.0
