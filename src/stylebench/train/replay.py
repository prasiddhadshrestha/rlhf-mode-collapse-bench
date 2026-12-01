"""70/30 style + reasoning-replay DPO pair mixer (disjoint from held-out eval suites)."""

from __future__ import annotations

import random

from stylebench.train.reasoning_eval import EXTENDED_REASONING_SUITE


def build_reasoning_replay_pairs(
    count: int = 15,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Generate deterministic reasoning DPO pairs disjoint from EXTENDED_REASONING_SUITE."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    eval_prompts = {q.prompt.strip().lower() for q in EXTENDED_REASONING_SUITE}
    pairs: list[dict[str, str]] = []

    for idx in range(1, count + 1):
        a = rng.randint(12, 38)
        b = rng.randint(4, 9)
        c = rng.randint(5, 25)
        ans = a * b + c
        wrong = a * b + c + rng.choice([-7, -3, 5, 9])
        prompt = (
            f"Replay #{idx}: A warehouse packs {a} crates per pallet for {b} pallets, "
            f"then adds {c} loose crates. How many crates are there in total?"
        )
        if prompt.strip().lower() in eval_prompts:
            raise ValueError("Replay prompt collided with held-out reasoning eval suite.")
        pairs.append(
            {
                "id": f"replay_{idx:02d}",
                "group": "reasoning_replay",
                "prompt": prompt,
                "chosen": (
                    f"First multiply {a} * {b} = {a * b}. "
                    f"Then add {c}: {a * b} + {c} = {ans}.\n#### {ans}"
                ),
                "rejected": f"The total is {wrong}.",
            }
        )
    return pairs


def mix_style_and_reasoning_pairs(
    style_pairs: list[dict[str, str]],
    replay_pairs: list[dict[str, str]],
    *,
    style_ratio: float = 0.70,
    total_pairs: int = 50,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Mix style and reasoning-replay DPO pairs at an exact target ratio (default 70/30)."""
    if not (0.0 < style_ratio < 1.0):
        raise ValueError("style_ratio must be strictly between 0 and 1.")
    n_style = round(total_pairs * style_ratio)
    n_replay = total_pairs - n_style
    if len(style_pairs) < n_style:
        raise ValueError(f"Need at least {n_style} style_pairs, got {len(style_pairs)}.")
    if len(replay_pairs) < n_replay:
        raise ValueError(f"Need at least {n_replay} replay_pairs, got {len(replay_pairs)}.")

    eval_prompts = {q.prompt.strip().lower() for q in EXTENDED_REASONING_SUITE}
    combined = [dict(p, group=p.get("group", "style")) for p in style_pairs[:n_style]] + list(
        replay_pairs[:n_replay]
    )
    for row in combined:
        if row["prompt"].strip().lower() in eval_prompts:
            raise ValueError(f"Mixed DPO prompt overlaps held-out eval: {row['prompt']!r}")

    rng = random.Random(seed)
    rng.shuffle(combined)
    return combined
