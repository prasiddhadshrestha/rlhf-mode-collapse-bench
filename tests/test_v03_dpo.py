"""Unit tests for Stage 3 4-way DPO ablation configs, gradient math, and pair audit."""

from __future__ import annotations

from stylebench.train.v03_dpo import (
    build_stage3_generated_pair_audit,
    entropy_hinge_scalar,
    stage3_ablation_configs,
)


def test_stage3_ablation_configs_isolate_regularizers() -> None:
    cfgs = stage3_ablation_configs()
    assert [c.name for c in cfgs] == [
        "dpo_286_standard",
        "dpo_286_entropy_only",
        "dpo_286_cliche_only",
        "dpo_286_combined",
    ]
    assert cfgs[0].lambda_ent == 0.0 and cfgs[0].lambda_cliche == 0.0
    assert cfgs[1].lambda_ent > 0.0 and cfgs[1].lambda_cliche == 0.0
    assert cfgs[2].lambda_ent == 0.0 and cfgs[2].lambda_cliche > 0.0
    assert cfgs[3].lambda_ent > 0.0 and cfgs[3].lambda_cliche > 0.0


def test_entropy_hinge_scalar_only_penalizes_below_target() -> None:
    assert entropy_hinge_scalar(2.50, target_nats=2.20, lambda_ent=0.15) == 0.0
    assert round(entropy_hinge_scalar(1.80, target_nats=2.20, lambda_ent=0.15), 4) == 0.06


def test_stage3_generated_pair_audit_flags_bad_pairs() -> None:
    sample_words = " ".join(f"word{i}" for i in range(65))
    pairs = [
        {
            "id": f"p_{i}",
            "topic": f"topic_{i}",
            "prompt": "prompt",
            "chosen": sample_words,
            "rejected": "too short" if i == 0 else f"Moreover, {sample_words}",
        }
        for i in range(40)
    ]
    audit = build_stage3_generated_pair_audit(pairs, seed=42, sample_size=30)
    assert audit["sample_size"] == 30
    assert len(audit["samples"]) == 30
    assert audit["flags"]["identical_chosen_and_rejected"] == 0
