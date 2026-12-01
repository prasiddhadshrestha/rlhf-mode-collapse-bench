"""Unit tests for v0.2.0 Pillar 3: gentle In-Place-TTT sweep and 70/30 replay DPO mixer."""

from __future__ import annotations

import pytest

from stylebench.train.reasoning_eval import EXTENDED_REASONING_SUITE
from stylebench.train.replay import (
    build_reasoning_replay_pairs,
    mix_style_and_reasoning_pairs,
)
from stylebench.train.ttt import InPlaceTTTConfig, gentle_ttt_sweep_configs


def test_gentle_ttt_sweep_reduces_steps_and_lr() -> None:
    baseline = InPlaceTTTConfig()
    configs = gentle_ttt_sweep_configs()
    assert [cfg.inner_steps for cfg in configs] == [1, 2, 3]
    for cfg in configs:
        assert cfg.inner_steps < baseline.inner_steps
        assert cfg.ttt_lr < baseline.ttt_lr


def test_70_30_replay_dpo_mixer_exact_ratio_and_disjoint() -> None:
    style_pairs = [
        {"id": f"st_{i}", "prompt": f"Write essay #{i}", "chosen": "human", "rejected": "slop"}
        for i in range(40)
    ]
    replay_pairs = build_reasoning_replay_pairs(count=20, seed=42)
    mixed = mix_style_and_reasoning_pairs(
        style_pairs,
        replay_pairs,
        style_ratio=0.70,
        total_pairs=50,
        seed=42,
    )
    assert len(mixed) == 50
    n_replay = sum(1 for row in mixed if row["group"] == "reasoning_replay")
    n_style = sum(1 for row in mixed if row["group"] == "style")
    assert n_style == 35
    assert n_replay == 15

    eval_prompts = {q.prompt.strip().lower() for q in EXTENDED_REASONING_SUITE}
    assert all(row["prompt"].strip().lower() not in eval_prompts for row in mixed)


def test_mixer_rejects_insufficient_pairs() -> None:
    with pytest.raises(ValueError, match="Need at least 35 style_pairs"):
        mix_style_and_reasoning_pairs([], build_reasoning_replay_pairs(15))
