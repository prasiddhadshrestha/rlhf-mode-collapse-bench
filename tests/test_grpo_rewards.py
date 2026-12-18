"""Unit tests for v0.4.0 / v0.4.1 GSM8K strict, lenient, and coin-flip GRPO rewards."""

from __future__ import annotations

import random

from stylebench.grpo_rewards import (
    cut_at_next_question,
    extract_gsm8k_answer,
    extract_gsm8k_lenient_answer,
    format_gsm8k_base_prompt,
    gsm8k_coinflip_rewards,
    gsm8k_correctness_rewards,
    gsm8k_format_rewards,
    gsm8k_lenient_correctness_rewards,
    has_gsm8k_format,
    is_gsm8k_correct,
    is_gsm8k_correct_lenient,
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


def test_lenient_parser_handles_bulleted_hash_last_number_and_runon_question() -> None:
    # Multi-#### bulleted steps: ignores #### and takes the FINAL numeric literal
    bulleted = "#### Step 1: 6 * 7 = 42.\n#### Step 2: 42 + 8 = 50.\n#### 50"
    assert extract_gsm8k_lenient_answer(bulleted) == "50"
    assert is_gsm8k_correct_lenient(bulleted, "#### 50") is True

    # Plain prose with no #### -> takes LAST number in the cut text
    plain_prose = "She bought 3 apples at $2 each, spending $6.00 total."
    assert extract_gsm8k_lenient_answer(plain_prose) == "6"

    # Run-on guard: cuts at first "\nQuestion:" before parsing either path
    runon_hash = "2 + 2 = 4.\n#### 4\nQuestion: What is 10 + 10?\nSolution:\n#### 20"
    assert cut_at_next_question(runon_hash) == "2 + 2 = 4.\n#### 4"
    assert extract_gsm8k_lenient_answer(runon_hash) == "4"

    runon_plain = "Total cost is $1,250.\nQuestion: What is 3 + 3?\nSolution: 6"
    assert extract_gsm8k_lenient_answer(runon_plain) == "1250"
    assert is_gsm8k_correct_lenient(runon_plain, "#### 1250") is True

    # Leading-dot decimals, negative answers, and "\n\nProblem 2:" run-ons
    assert extract_gsm8k_lenient_answer("It takes .5 hours.") == "0.5"
    assert extract_gsm8k_lenient_answer("The temperature drops to -12.5 degrees.") == "-12.5"
    assert extract_gsm8k_lenient_answer("Net profit = -$1,250.00") == "-1250"
    assert extract_gsm8k_lenient_answer("In 2024-2025, output was 42.") == "42"
    runon_problem = "The answer is 18.\n\nProblem 2: What is 4 * 5?\n20"
    assert extract_gsm8k_lenient_answer(runon_problem) == "18"

    # No numbers at all -> None
    assert extract_gsm8k_lenient_answer("No numeric answer here.") is None
    assert is_gsm8k_correct_lenient("No numeric answer here.", "#### 42") is False


def test_is_gsm8k_correct_accepts_raw_or_gold_dataset_format() -> None:
    gold_full = "Natalia sold 48/2 = <<48/2=24>>24 clips.\n48+24 = <<48+24=72>>72.\n#### 72"
    assert is_gsm8k_correct("We add 48 and 24.\n#### 72", gold_full) is True
    assert is_gsm8k_correct("We add 48 and 24.\n#### 72.0", "72") is True
    assert is_gsm8k_correct("We add 48 and 24.\n#### 71", gold_full) is False
    assert is_gsm8k_correct("The answer is 72 without marker.", gold_full) is False
    assert is_gsm8k_correct_lenient("The answer is 72 without marker.", gold_full) is True


def test_reward_vectors_coinflip_and_base_prompt_format() -> None:
    comps = [
        "Step 1: 6 * 7 = 42.\n#### 42",
        "Step 1: 6 * 7 = 40.\n#### 40",
        "I think it is 42",
    ]
    golds = ["#### 42", "#### 42", "#### 42"]
    assert gsm8k_correctness_rewards(comps, golds) == [1.0, 0.0, 0.0]
    assert gsm8k_lenient_correctness_rewards(comps, golds) == [1.0, 0.0, 1.0]
    assert gsm8k_format_rewards(comps, bonus=0.2) == [0.2, 0.2, 0.0]

    coin1 = gsm8k_coinflip_rewards(comps * 4, rng=random.Random(42))
    coin2 = gsm8k_coinflip_rewards(comps * 4, rng=random.Random(42))
    assert coin1 == coin2
    assert set(coin1).issubset({0.0, 1.0})

    prompt = format_gsm8k_base_prompt("What is 2 + 2?")
    assert "####" in prompt
    assert "Question: What is 2 + 2?" in prompt
    assert prompt.endswith("Solution:\n")
