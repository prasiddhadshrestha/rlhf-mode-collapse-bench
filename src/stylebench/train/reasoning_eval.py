"""Reasoning & arithmetic retention suites (v0.1 10-item + v0.2 50-item GSM8K-style)."""

from __future__ import annotations

from dataclasses import dataclass
import re

RECOMMENDED_MAX_NEW_TOKENS = 128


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


def _build_gsm8k_style_40() -> tuple[ReasoningQuestion, ...]:
    """Generate 40 deterministic multi-step GSM8K-style word problems."""
    items: list[ReasoningQuestion] = []
    # 10 multi-item shopping totals
    for i in range(1, 11):
        a_qty, b_qty = i + 2, i + 4
        a_price, b_price = 5 + i, 3
        total = a_qty * a_price + b_qty * b_price
        items.append(
            ReasoningQuestion(
                id=f"g{i:02d}_shop",
                prompt=(
                    f"Maya buys {a_qty} notebooks at ${a_price} each and {b_qty} markers at "
                    f"${b_price} each. What is the total cost in dollars?"
                ),
                expected_answer=str(total),
            )
        )
    # 10 two-leg distance/rate problems
    for i in range(1, 11):
        d1, d2 = 40 * i, 30 * (i + 1)
        items.append(
            ReasoningQuestion(
                id=f"g{10 + i:02d}_dist",
                prompt=(
                    f"A cyclist rides {d1} km in the morning, rests, and rides {d2} km in the "
                    f"afternoon, then rides 15 km back toward camp. What is the net distance "
                    f"from camp in km?"
                ),
                expected_answer=str(d1 + d2 - 15),
            )
        )
    # 10 percentage discount + tax/remaining problems
    for i in range(1, 11):
        base = 100 * i
        discount = int(base * 0.20)
        final_price = base - discount + 10
        items.append(
            ReasoningQuestion(
                id=f"g{20 + i:02d}_pct",
                prompt=(
                    f"A jacket listed at ${base} is discounted by 20%, and shipping costs $10. "
                    f"How many dollars does the customer pay in total?"
                ),
                expected_answer=str(final_price),
            )
        )
    # 10 production/allocation division problems
    for i in range(1, 11):
        batches = i + 3
        per_batch = 12
        broken = 4
        packed = batches * per_batch - broken
        items.append(
            ReasoningQuestion(
                id=f"g{30 + i:02d}_prod",
                prompt=(
                    f"A bakery bakes {batches} trays with {per_batch} muffins per tray. "
                    f"If {broken} muffins are dropped, how many muffins remain?"
                ),
                expected_answer=str(packed),
            )
        )
    return tuple(items)


EXTENDED_REASONING_SUITE: tuple[ReasoningQuestion, ...] = (
    REASONING_QUESTIONS + _build_gsm8k_style_40()
)

_GSM8K_HASH_RE = re.compile(r"####\s*(-?\d+(?:\.\d+)?)")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[A-Za-z]+")


def check_reasoning_answer(raw_response: str, expected: str) -> bool:
    """Deterministically check whether the model's response matches the expected answer."""
    cleaned = raw_response.strip().lower()
    exp = expected.strip().lower()
    if not cleaned:
        return False

    if exp.isdigit():
        hash_match = _GSM8K_HASH_RE.search(cleaned)
        if hash_match:
            try:
                return float(hash_match.group(1)) == float(exp)
            except ValueError:
                return False

        numbers = _NUMBER_RE.findall(cleaned)
        if not numbers:
            return False
        last_num = numbers[-1]
        try:
            return float(last_num) == float(exp)
        except ValueError:
            return False

    words = _WORD_RE.findall(cleaned)
    return bool(words) and (words[0] == exp or words[-1] == exp)


def score_reasoning_batch(
    responses: dict[str, str],
    suite: tuple[ReasoningQuestion, ...] = REASONING_QUESTIONS,
) -> dict[str, object]:
    """Score a dict mapping question_id -> raw model text against a question suite."""
    details: list[dict[str, object]] = []
    correct = 0
    for q in suite:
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
        "total": len(suite),
        "accuracy": round(correct / len(suite), 4),
        "details": details,
    }
