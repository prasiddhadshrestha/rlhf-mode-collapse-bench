"""Module 2 GPU/CPU probing suite for Qwen3-4B Base vs. Instruct & Decoding Physics."""

from stylebench.probe.decoding import (
    DECODING_PRESETS,
    DecodingPreset,
    build_cliche_bias_map,
)
from stylebench.probe.perplexity import (
    TokenProbSummary,
    compute_logprob_metrics_pure,
)
from stylebench.probe.prompts import BENCHMARK_PROMPTS, PromptSpec

__all__ = [
    "BENCHMARK_PROMPTS",
    "DECODING_PRESETS",
    "DecodingPreset",
    "PromptSpec",
    "TokenProbSummary",
    "build_cliche_bias_map",
    "compute_logprob_metrics_pure",
]
