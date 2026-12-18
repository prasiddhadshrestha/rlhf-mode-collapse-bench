"""Deterministic GSM8K answer extraction and verifiable GRPO reward functions (v0.4.0 / v0.4.1).

v0.4.0 used strict ``#### <num>`` extraction + a 0.2 format bonus (which produced format learning).
v0.4.1 adds a format-independent lenient parser (cut at first ``\\nQuestion:`` / ``\\nProblem N:``,
ignore ``####`` entirely, take the last numeric literal in the cut text), pure correctness reward
(no format bonus), and a deterministic coin-flip control reward (Shao et al., 2025).
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

# Matches the canonical GSM8K final-answer marker "#### <number>" (allowing commas, $, sign).
_HASH_ANSWER_RE = re.compile(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)")
# Splits off base-model run-on follow-up questions ("\nQuestion:" or "\nProblem 2:").
_NEXT_QUESTION_RE = re.compile(r"\r?\n(?:Question|Problem)(?:\s+\d+)?\s*:")
# Matches numeric literals including leading-dot decimals (".5", "-$1,250.00", "42"),
# while avoiding hyphens inside hyphenated tokens/ranges (e.g. "2024-2025") and trailing commas.
_LENIENT_NUMBER_RE = re.compile(
    r"(?<!\w)[-+]?\$?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
    r"|\$[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
)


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


def cut_at_next_question(text: str) -> str:
    """Truncate a base-model completion at the first ``\\nQuestion:`` run-on boundary.

    WHY: Untemplated base models frequently invent a second GSM8K question after finishing
    the first answer. Cutting at the first ``\\nQuestion:`` prevents grading a hallucinated
    follow-up problem.
    """
    return _NEXT_QUESTION_RE.split(text, maxsplit=1)[0]


def extract_gsm8k_answer(text: str) -> str | None:
    """Strict v0.4.0 extractor: final normalized numeric answer from ``#### <num>``."""
    matches = _HASH_ANSWER_RE.findall(text)
    if not matches:
        return None
    return normalize_numeric_answer(matches[-1])


def extract_gsm8k_lenient_answer(text: str) -> str | None:
    """Format-independent v0.4.1 extractor (ignores ``####`` entirely).

    1. Cut at the first ``\\nQuestion:`` (or ``\\nProblem N:``) run-on boundary.
    2. Return the LAST numeric literal in the cut text.

    WHY: Step-0 pilot audit showed Qwen3-1.7B-Base uses ``####`` as a per-step
    bullet (33/40 disagreements ended with gold after multiple ``####`` lines).
    Ignoring ``####`` prevents format leakage between real and coin-flip rewards.
    """
    cut = cut_at_next_question(text)
    all_nums = _LENIENT_NUMBER_RE.findall(cut)
    if not all_nums:
        return None
    return normalize_numeric_answer(all_nums[-1])


def has_gsm8k_format(text: str) -> bool:
    """Return True if the completion (cut at next question) contains ``#### <num>``."""
    return _HASH_ANSWER_RE.search(cut_at_next_question(text)) is not None


def _normalize_gold(gold_answer: str) -> str | None:
    gold_extracted = extract_gsm8k_answer(gold_answer)
    return gold_extracted if gold_extracted is not None else normalize_numeric_answer(gold_answer)


def is_gsm8k_correct(completion: str, gold_answer: str) -> bool:
    """Strict v0.4.0 scorer: True iff strict ``#### <num>`` equals normalized gold answer."""
    pred = extract_gsm8k_answer(completion)
    gold = _normalize_gold(gold_answer)
    if pred is None or gold is None:
        return False
    return pred == gold


def is_gsm8k_correct_lenient(completion: str, gold_answer: str) -> bool:
    """Format-independent v0.4.1 scorer: True iff lenient answer equals normalized gold answer."""
    pred = extract_gsm8k_lenient_answer(completion)
    gold = _normalize_gold(gold_answer)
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
    """Strict binary verifiable correctness reward (1.0 if strict match, else 0.0)."""
    if len(completions) != len(gold_answers):
        raise ValueError("completions and gold_answers must have equal length")
    return [
        1.0 if is_gsm8k_correct(comp, gold) else 0.0
        for comp, gold in zip(completions, gold_answers, strict=True)
    ]


def gsm8k_lenient_correctness_rewards(
    completions: Sequence[str],
    gold_answers: Sequence[str],
) -> list[float]:
    """Format-free v0.4.1 binary correctness reward (1.0 if lenient match, else 0.0)."""
    if len(completions) != len(gold_answers):
        raise ValueError("completions and gold_answers must have equal length")
    return [
        1.0 if is_gsm8k_correct_lenient(comp, gold) else 0.0
        for comp, gold in zip(completions, gold_answers, strict=True)
    ]


def gsm8k_coinflip_rewards(
    completions: Sequence[str],
    *,
    rng: random.Random,
) -> list[float]:
    """Shao et al. (2025) spurious-reward control: independent 50/50 coin flip per completion."""
    return [1.0 if rng.random() < 0.5 else 0.0 for _ in completions]


def gsm8k_format_rewards(
    completions: Sequence[str],
    *,
    bonus: float = 0.2,
) -> list[float]:
    """Small format reward (default 0.2) for emitting a valid ``#### <num>`` suffix."""
    return [bonus if has_gsm8k_format(comp) else 0.0 for comp in completions]
