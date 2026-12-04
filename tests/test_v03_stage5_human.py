"""Unit tests for Stage 5 blind human evaluation builder and scorer."""

from __future__ import annotations

from pathlib import Path

from stylebench.v03_stage5_human import (
    build_blind_eval_pack,
    render_blind_eval_html,
    score_blind_human_ratings,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_stage5_blind_pack_and_scorer(tmp_path: Path) -> None:
    raw_path = REPO_ROOT / "reports" / "v03_stage4_raw_outputs.jsonl"
    pairs, key = build_blind_eval_pack(raw_path, seed=42)
    assert len(pairs) == 30
    assert len(key) == 30

    html_path = render_blind_eval_html(pairs, tmp_path / "blind.html")
    content = html_path.read_text(encoding="utf-8")
    assert "kv_high_burstiness" not in content
    assert "matched_baseline" not in content

    # Simulate 20 KV wins, 5 baseline wins, 5 ties -> 20/25 = 0.80 (>= 0.65, >= 20 decisive)
    fake_ratings = []
    for idx, p in enumerate(pairs):
        pid = p["prompt_id"]
        if idx < 20:
            choice = "A" if key[pid]["A"] == "kv_high_burstiness" else "B"
        elif idx < 25:
            choice = "A" if key[pid]["A"] == "matched_baseline" else "B"
        else:
            choice = "Tie"
        fake_ratings.append(
            {"prompt_id": pid, "naturalness": choice, "specificity": choice, "flow": choice}
        )

    scored = score_blind_human_ratings(fake_ratings, key)
    nat = scored["naturalness"]
    assert nat["intervention_wins"] == 20
    assert nat["baseline_wins"] == 5
    assert nat["ties"] == 5
    assert nat["decisive_count"] == 25
    assert nat["decisive_preference_rate"] == 0.8
    assert nat["passes_65pct_min20_rule"] is True
