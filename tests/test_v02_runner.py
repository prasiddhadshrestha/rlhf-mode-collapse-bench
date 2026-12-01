"""Unit tests for the unified v0.2.0 sweep plan and CPU dry-run runner."""

from __future__ import annotations

import json
from pathlib import Path

from stylebench.v02_runner import build_v02_sweep_plan
from stylebench.v02_runner import main as v02_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_v02_sweep_plan_wires_all_pillars() -> None:
    plan = build_v02_sweep_plan(REPO_ROOT / "data" / "public" / "human_public_domain.jsonl")
    assert plan.seeds == (42, 1337, 2026)
    assert plan.eval_doc_count == 10
    assert plan.reasoning_question_count == 50
    assert plan.max_new_tokens == 128
    assert [cfg["inner_steps"] for cfg in plan.ttt_configs] == [1, 2, 3]
    assert plan.dpo_total_pairs == 50
    assert plan.dpo_replay_pairs == 15


def test_v02_runner_cli_dry_run(capsys) -> None:
    exit_code = v02_main(
        [
            "--eval-corpus",
            str(REPO_ROOT / "data" / "public" / "human_public_domain.jsonl"),
            "--ai-corpus",
            str(REPO_ROOT / "data" / "public" / "ai_rlhf_baseline.jsonl"),
            "--dry-run",
        ]
    )
    assert exit_code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["plan"]["reasoning_question_count"] == 50
    assert data["dry_run"]["human_docs"] == 10
