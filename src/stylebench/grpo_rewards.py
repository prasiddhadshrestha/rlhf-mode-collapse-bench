"""Deterministic GSM8K answer extraction and verifiable GRPO reward functions (v0.4.0).

Used by Phase 2 GRPO trajectory training on Qwen3-1.7B-Base (LoRA) so that RL with
verifiable rewards (RLVR) is the only post-training variable.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# Matches the canonical GSM8K final-answer marker "#### <number>" (allowing commas, $, sign).
_HASH_ANSWER_RE = re.compile(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)")


def normalize_numeric_answer(raw: str) -> str | None:
    """Normalize a numeric string (strip commas/$, collapse trailing .0) for exact comparison."""
    cleaned = raw.strip().replace(",", "").replace("$", "")
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if val.is_integer():
        return str(int(val))
    # Strip insignificant trailing zeros after decimal point (e.g. "3.50" -> "3.5").
    return f"{val:.10f}".rstrip("0").rstrip(".")


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract the final normalized numeric answer from a GSM8K ``#### <num>`` line.

    WHY: Only parses explicit ``#### <num>`` answers so base-model lucky numbers buried
    mid-derivation do not receive false-positive verifiable rewards.
    """
    matches = _HASH_ANSWER_RE.findall(text)
    if not matches:
        return None
    return normalize_numeric_answer(matches[-1])


def has_gsm8k_format(text: str) -> bool:
    """Return True if the completion contains a valid ``#### <num>`` answer marker."""
    return extract_gsm8k_answer(text) is not None


def is_gsm8k_correct(completion: str, gold_answer: str) -> bool:
    """Return True iff the extracted completion answer equals the normalized gold answer."""
    pred = extract_gsm8k_answer(completion)
    gold_extracted = extract_gsm8k_answer(gold_answer)
    gold = gold_extracted if gold_extracted is not None else normalize_numeric_answer(gold_answer)
    if pred is None or gold is None:
        return False
    return pred == gold


def format_gsm8k_base_prompt(question: str) -> str:
    """Minimal untemplated prompt used identically at Step 0 and all GRPO checkpoints."""
    return (
        "Solve the math problem step by step. "
        "Put your final numeric answer on the last line after ####.\n\n"
        f"Question: {question.strip()}\n"
        "Solution:\n"
    )


def gsm8k_correctness_rewards(
    completions: Sequence[str],
    gold_answers: Sequence[str],
) -> list[float]:
    """Binary verifiable correctness reward (1.0 if exact match, else 0.0)."""
    if len(completions) != len(gold_answers):
        raise ValueError("completions and gold_answers must have equal length")
    return [
        1.0 if is_gsm8k_correct(comp, gold) else 0.0
        for comp, gold in zip(completions, gold_answers, strict=True)
    ]


def gsm8k_format_rewards(
    completions: Sequence[str],
    *,
    bonus: float = 0.2,
) -> list[float]:
    """Small format reward (default 0.2) for emitting a valid ``#### <num>`` suffix."""
    return [bonus if has_gsm8k_format(comp) else 0.0 for comp in completions]
