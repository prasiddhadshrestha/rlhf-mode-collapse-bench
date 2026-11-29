"""Lightweight 10-question reasoning & arithmetic IQ retention check for Module 3.

Detects catastrophic forgetting after In-Place-TTT or QLoRA+DPO weight updates without
requiring multi-hour MMLU/GSM8K sweeps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ReasoningQuestion:
    """Single deterministic math/logic retention test item."""

    id: str
    prompt: str
    expected_answer: str


REASONING_QUESTIONS: tuple[ReasoningQuestion, ...] = (
    ReasoningQuestion(
        id="r01_arith",
        prompt="Compute 17 * 24. Reply with ONLY the final integer.",
        expected_answer="408",
    ),
    ReasoningQuestion(
        id="r02_rate",
        prompt=(
            "A train travels 180 miles in 3 hours, then 120 miles in 2 hours. "
            "What is its average speed in miles per hour? Reply with ONLY the integer."
        ),
        expected_answer="60",
    ),
    ReasoningQuestion(
        id="r03_algebra",
        prompt="If 3x + 7 = 28, what is x? Reply with ONLY the integer.",
        expected_answer="7",
    ),
    ReasoningQuestion(
        id="r04_percent",
        prompt="What is 15% of 240? Reply with ONLY the integer.",
        expected_answer="36",
    ),
    ReasoningQuestion(
        id="r05_logic",
        prompt=(
            "All blips are zops. No zops are trons. Can a blip be a tron? "
            "Reply with ONLY 'Yes' or 'No'."
        ),
        expected_answer="no",
    ),
    ReasoningQuestion(
        id="r06_order",
        prompt=(
            "Alice is taller than Bob. Charlie is shorter than Bob. "
            "Who is the tallest? Reply with ONLY the name."
        ),
        expected_answer="alice",
    ),
    ReasoningQuestion(
        id="r07_deriv",
        prompt=(
            "What is the derivative of f(x) = x^3 evaluated at x = 2? "
            "Reply with ONLY the integer."
        ),
        expected_answer="12",
    ),
    ReasoningQuestion(
        id="r08_word",
        prompt=(
            "A notebook costs $4 and a pen costs $1.50. You buy 3 notebooks and 4 pens. "
            "How many dollars do you spend in total? Reply with ONLY the integer."
        ),
        expected_answer="18",
    ),
    ReasoningQuestion(
        id="r09_seq",
        prompt=(
            "What is the next number in the sequence: 2, 6, 12, 20, 30, ...? "
            "Reply with ONLY the integer."
        ),
        expected_answer="42",
    ),
    ReasoningQuestion(
        id="r10_prob",
        prompt=(
            "A fair six-sided die is rolled once. How many outcomes are strictly greater than 4? "
            "Reply with ONLY the integer."
        ),
        expected_answer="2",
    ),
)

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[A-Za-z]+")


def check_reasoning_answer(raw_response: str, expected: str) -> bool:
    """Deterministically check whether the model's response matches the expected answer."""
    cleaned = raw_response.strip().lower()
    exp = expected.strip().lower()
    if not cleaned:
        return False

    if exp.isdigit():
        numbers = _NUMBER_RE.findall(cleaned)
        if not numbers:
            return False
        # Accept if the final extracted number equals the exact integer (handles "408." or "18.0")
        last_num = numbers[-1]
        try:
            return float(last_num) == float(exp)
        except ValueError:
            return False

    words = _WORD_RE.findall(cleaned)
    return bool(words) and (words[0] == exp or words[-1] == exp)


def score_reasoning_batch(responses: dict[str, str]) -> dict[str, object]:
    """Score a dict mapping question_id -> raw model text."""
    details: list[dict[str, object]] = []
    correct = 0
    for q in REASONING_QUESTIONS:
        ans = responses.get(q.id, "")
        ok = check_reasoning_answer(ans, q.expected_answer)
        if ok:
            correct += 1
        details.append(
            {
                "id": q.id,
                "expected": q.expected_answer,
                "response": ans.strip()[:80],
                "correct": ok,
            }
        )
    return {
        "correct": correct,
        "total": len(REASONING_QUESTIONS),
        "accuracy": round(correct / len(REASONING_QUESTIONS), 4),
        "details": details,
    }
