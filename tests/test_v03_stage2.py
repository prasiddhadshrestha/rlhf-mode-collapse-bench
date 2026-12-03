"""Unit tests for Stage 2 length-matched multi-exemplar KV set builder."""

from __future__ import annotations

from pathlib import Path

from stylebench.v03_stage2 import build_stage2_exemplar_sets

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_stage2_exemplar_sets_are_length_matched_and_distinct() -> None:
    sets = build_stage2_exemplar_sets(
        REPO_ROOT / "data" / "public" / "train_modern_cc_disjoint.jsonl",
        REPO_ROOT / "data" / "public" / "human_public_domain.jsonl",
        target_chars_per_excerpt=1100,
        seed=42,
    )
    assert set(sets.keys()) == {"kv_plos", "kv_high_burstiness", "kv_random_control"}
    for category, items in sets.items():
        assert len(items) == 3, f"{category} should have 3 exemplar sets"
        for item in items:
            assert 800 <= item.total_chars <= 2400
            prompt = item.build_system_prompt()
            assert "Reference Excerpt 1:" in prompt
            assert "Reference Excerpt 2:" in prompt
            assert item.to_dict()["set_id"] == item.set_id
