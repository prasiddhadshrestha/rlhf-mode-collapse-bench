"""Seeded bootstrap 95% confidence intervals and multi-seed telemetry aggregation."""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

DEFAULT_SEEDS: tuple[int, ...] = (42, 1337, 2026)


@dataclass(frozen=True)
class BootstrapCI:
    """Mean, standard deviation, and percentile bootstrap confidence interval."""

    mean: float
    std: float
    lower: float
    upper: float
    n: int

    def format_ci(self, digits: int = 3) -> str:
        """Render as 'mean [lower, upper]' for benchmark tables."""
        return f"{self.mean:.{digits}f} [{self.lower:.{digits}f}, {self.upper:.{digits}f}]"


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a deterministic percentile bootstrap confidence interval."""
    if not values:
        raise ValueError("Cannot compute bootstrap CI on empty values.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly between 0 and 1.")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100.")

    n = len(values)
    mean_val = statistics.fmean(values)
    std_val = statistics.stdev(values) if n >= 2 else 0.0
    if n == 1 or std_val == 0.0:
        return BootstrapCI(mean=mean_val, std=0.0, lower=mean_val, upper=mean_val, n=n)

    rng = random.Random(seed)
    boot_means = sorted(
        statistics.fmean(rng.choices(values, k=n)) for _ in range(n_resamples)
    )
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(alpha * n_resamples))
    hi_idx = min(n_resamples - 1, int((1.0 - alpha) * n_resamples) - 1)
    return BootstrapCI(
        mean=round(mean_val, 4),
        std=round(std_val, 4),
        lower=round(boot_means[lo_idx], 4),
        upper=round(boot_means[hi_idx], 4),
        n=n,
    )


def aggregate_seed_runs(
    seed_metrics: list[dict[str, float]],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, BootstrapCI]:
    """Aggregate scalar metrics across multiple random-seed evaluation runs."""
    if not seed_metrics:
        raise ValueError("seed_metrics must contain at least one seed run.")
    keys = sorted({k for row in seed_metrics for k in row})
    summary: dict[str, BootstrapCI] = {}
    for key in keys:
        vals = [float(row[key]) for row in seed_metrics if key in row]
        summary[key] = bootstrap_ci(vals, n_resamples=n_resamples, seed=seed)
    return summary


def question_level_bootstrap_ci(
    correct_flags: list[bool],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute raw k/n accuracy and question-level bootstrap 95% CI."""
    if not correct_flags:
        raise ValueError("correct_flags must not be empty.")
    numeric = [1.0 if flag else 0.0 for flag in correct_flags]
    ci = bootstrap_ci(numeric, n_resamples=n_resamples, confidence=confidence, seed=seed)
    correct = sum(1 for flag in correct_flags if flag)
    return {
        "correct": correct,
        "total": len(correct_flags),
        "accuracy": ci.mean,
        "lower": ci.lower,
        "upper": ci.upper,
    }


def paired_question_diff_ci(
    baseline_flags: list[bool],
    intervention_flags: list[bool],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute paired question-level delta (intervention - baseline) and bootstrap CI."""
    if len(baseline_flags) != len(intervention_flags):
        raise ValueError("baseline_flags and intervention_flags must have identical length.")
    if not baseline_flags:
        raise ValueError("Paired question flags must not be empty.")
    diffs = [
        float(int(after) - int(before))
        for before, after in zip(baseline_flags, intervention_flags, strict=True)
    ]
    ci = bootstrap_ci(diffs, n_resamples=n_resamples, confidence=confidence, seed=seed)
    base_hits = sum(1 for flag in baseline_flags if flag)
    int_hits = sum(1 for flag in intervention_flags if flag)
    return {
        "baseline_correct": base_hits,
        "intervention_correct": int_hits,
        "delta_questions": int_hits - base_hits,
        "total": len(baseline_flags),
        "mean_diff": ci.mean,
        "lower": ci.lower,
        "upper": ci.upper,
    }
