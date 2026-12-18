"""Unit tests for v0.4.0 Phase 2 GSM8K verifiable GRPO reward functions."""

from __future__ import annotations

from stylebench.grpo_rewards import (
    extract_gsm8k_answer,
    format_gsm8k_base_prompt,
    gsm8k_correctness_rewards,
    gsm8k_format_rewards,
    has_gsm8k_format,
    is_gsm8k_correct,
    normalize_numeric_answer,
)


def test_normalize_numeric_answer_handles_commas_currency_and_floats() -> None:
    assert normalize_numeric_answer("1,250") == "1250"
    assert normalize_numeric_answer("$42.00") == "42"
    assert normalize_numeric_answer("-3.50") == "-3.5"
    assert normalize_numeric_answer("not_a_number") is None


def test_extract_gsm8k_answer_requires_hash_marker_and_takes_last() -> None:
    trace = "Intermediate step gives 10.\nActually 10 * 5 = 50.\n#### $50.0\n"
    assert extract_gsm8k_answer(trace) == "50"
    assert has_gsm8k_format(trace) is True

    no_marker = "Therefore the final answer is 50."
    assert extract_gsm8k_answer(no_marker) is None
    assert has_gsm8k_format(no_marker) is False


def test_is_gsm8k_correct_accepts_raw_or_gold_dataset_format() -> None:
    gold_full = "Natalia sold 48/2 = <<48/2=24>>24 clips.\n48+24 = <<48+24=72>>72.\n#### 72"
    assert is_gsm8k_correct("We add 48 and 24.\n#### 72", gold_full) is True
    assert is_gsm8k_correct("We add 48 and 24.\n#### 72.0", "72") is True
    assert is_gsm8k_correct("We add 48 and 24.\n#### 71", gold_full) is False
    assert is_gsm8k_correct("The answer is 72 without marker.", gold_full) is False


def test_reward_vectors_and_base_prompt_format() -> None:
    comps = [
        "Step 1: 6 * 7 = 42.\n#### 42",
        "Step 1: 6 * 7 = 40.\n#### 40",
        "I think it is 42",
    ]
    golds = ["#### 42", "#### 42", "#### 42"]
    assert gsm8k_correctness_rewards(comps, golds) == [1.0, 0.0, 0.0]
    assert gsm8k_format_rewards(comps, bonus=0.2) == [0.2, 0.2, 0.0]

    prompt = format_gsm8k_base_prompt("What is 2 + 2?")
    assert "####" in prompt
    assert "Question: What is 2 + 2?" in prompt
    assert prompt.endswith("Solution:\n")
