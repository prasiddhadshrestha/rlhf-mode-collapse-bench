"""CPU-runnable unit tests for Module 2 Perplexity, Entropy, BPE Logit Bias, and Runner."""

import json
import math
from pathlib import Path

import pytest

from stylebench.benchmark import load_jsonl
from stylebench.probe.decoding import DECODING_PRESETS, build_cliche_bias_map
from stylebench.probe.perplexity import compute_logprob_metrics_pure
from stylebench.probe.prompts import BENCHMARK_PROMPTS
from stylebench.probe.runner import format_module2_markdown

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTokenizer:
    """Minimal BPE tokenizer stub testing leading-space variants and subword safety."""

    def __init__(self) -> None:
        self._vocab = {
            "moreover": [101],
            " moreover": [102],
            "Moreover": [103],
            " Moreover": [104],
            "delve": [201],
            " delve": [202],
            "Delve": [203],
            " Delve": [204],
            # Simulate a word splitting into a short 2-char prefix "in" + "tricate"
            "intricate": [301, 302],
            " intricate": [301, 302],
            "Intricate": [301, 302],
            " Intricate": [301, 302],
        }
        self._id_to_text = {
            101: "moreover",
            102: " moreover",
            103: "Moreover",
            104: " Moreover",
            201: "delve",
            202: " delve",
            203: "Delve",
            204: " Delve",
            301: "in",
            302: "tricate",
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._vocab.get(text, [])

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._id_to_text.get(i, "") for i in token_ids)


def test_uniform_logits_yield_exact_perplexity_and_entropy() -> None:
    logits = [[0.0, 0.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0, 1000.0]]
    summary = compute_logprob_metrics_pure(logits, [0, 3])
    assert summary.perplexity == pytest.approx(4.0, abs=1e-4)
    assert summary.mean_cross_entropy == pytest.approx(math.log(4.0), abs=1e-4)
    assert summary.mean_next_token_entropy == pytest.approx(math.log(4.0), abs=1e-4)
    assert summary.top1_prob_mean == pytest.approx(0.25, abs=1e-4)


def test_sharpened_logits_drop_entropy_and_perplexity() -> None:
    # Simulates RLHF sharpening probability mass onto token 0
    sharp = [[12.0, 0.0, 0.0, 0.0], [12.0, 0.0, 0.0, 0.0]]
    flat = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    s_sharp = compute_logprob_metrics_pure(sharp, [0, 0])
    s_flat = compute_logprob_metrics_pure(flat, [0, 0])

    assert s_sharp.perplexity < 1.01
    assert s_sharp.mean_next_token_entropy < 0.01
    assert s_sharp.mean_next_token_entropy < s_flat.mean_next_token_entropy


def test_cliche_bias_map_covers_variants_and_skips_short_subwords() -> None:
    tok = _FakeTokenizer()
    bias = build_cliche_bias_map(
        tok,
        penalty=-3.0,
        terms=("moreover", "delve", "intricate"),
        min_alpha_chars=4,
    )
    # All 4 variants of "moreover" and "delve" must be penalized
    for tid in (101, 102, 103, 104, 201, 202, 203, 204):
        assert bias[tid] == -3.0
    # Short subword "in" (id 301) must NOT be penalized
    assert 301 not in bias


def test_prompts_align_one_to_one_with_human_public_corpus() -> None:
    human = load_jsonl(REPO_ROOT / "data" / "public" / "human_public_domain.jsonl")
    assert len(BENCHMARK_PROMPTS) == len(human) == 10
    assert [p.topic for p in BENCHMARK_PROMPTS] == [h.topic for h in human]
    assert len(DECODING_PRESETS) == 4


def test_notebook_is_valid_json_and_formatter_renders_tables() -> None:
    nb_path = REPO_ROOT / "notebooks" / "module2_qwen3_probe.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5

    dummy_bundle = {
        "autopsies": {
            "Qwen/Qwen3-4B-Base": {
                "mean_cross_entropy": 2.45,
                "mean_perplexity": 11.59,
                "mean_next_token_entropy": 2.31,
                "mean_top1_prob": 0.42,
            },
            "Qwen/Qwen3-4B": {
                "mean_cross_entropy": 2.80,
                "mean_perplexity": 16.44,
                "mean_next_token_entropy": 1.72,
                "mean_top1_prob": 0.58,
            },
        },
        "preset_runs": {},
    }
    md = format_module2_markdown(dummy_bundle)
    assert "`Qwen/Qwen3-4B-Base`" in md
    assert "`Qwen/Qwen3-4B`" in md
