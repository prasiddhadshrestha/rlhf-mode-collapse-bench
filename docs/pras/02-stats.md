# 02: Multi-Seed Bootstrap (`src/stylebench/stats.py`)

**Scope:** Deterministic percentile bootstrap `95% CI` aggregation across seeds and items

## Mental Model
Instead of reporting a single lucky seed run (`v0.1.0`), `stats.py` aggregates runs across `DEFAULT_SEEDS = (42, 1337, 2026)` and computes a deterministic percentile bootstrap `95% CI` (`mean [lower, upper]`, `2,000` resamples).

## Statistical Caveat (Important for Research Defense)
- When `bootstrap_ci()` is called on only `n = 3` seed averages, sampling `k = 3` with replacement only produces a small discrete set of combinations, so the `[lower, upper]` interval is coarse (effectively bounded by min/max of the 3 seeds).
- When called on `n = 50` per-item evaluation scores, the bootstrap CI is smooth. Either way, 3-seed aggregation prevents cherry-picking a single seed.
