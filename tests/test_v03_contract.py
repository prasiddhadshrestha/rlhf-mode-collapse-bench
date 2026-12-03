"""Unit tests for v0.3.0 Stage 1 experimental contract, stats, and chat formatting."""

from __future__ import annotations

import json
from pathlib import Path

from stylebench.stats import paired_question_diff_ci, question_level_bootstrap_ci
from stylebench.v03_contract import (
    build_stage1_manifest,
    format_chat_prompt,
    sample_stage1_pair_audit,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _Qwen3TokenizerStub:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool = True,
    ) -> str:
        return f"qwen3:thinking={enable_thinking}:msgs={len(messages)}"


class _MistralTokenizerStub:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        return f"mistral:msgs={len(messages)}"


def test_format_chat_prompt_handles_qwen3_and_mistral() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    qwen_out = format_chat_prompt(_Qwen3TokenizerStub(), msgs, model_id="Qwen/Qwen3-8B")
    mistral_out = format_chat_prompt(
        _MistralTokenizerStub(), msgs, model_id="mistralai/Mistral-7B-Instruct-v0.3"
    )
    assert "thinking=False" in qwen_out
    assert mistral_out == "mistral:msgs=1"


def test_question_level_and_paired_bootstrap_ci() -> None:
    base = [True] * 48 + [False] * 2
    after = [True] * 47 + [False] * 3
    q_ci = question_level_bootstrap_ci(base, seed=42)
    assert q_ci["correct"] == 48
    assert q_ci["total"] == 50
    assert q_ci["lower"] <= q_ci["accuracy"] <= q_ci["upper"]

    diff_ci = paired_question_diff_ci(base, after, seed=42)
    assert diff_ci["delta_questions"] == -1
    assert diff_ci["lower"] <= diff_ci["mean_diff"] <= diff_ci["upper"]


def test_stage1_manifest_and_pair_audit_on_public_corpora() -> None:
    eval_path = REPO_ROOT / "data" / "public" / "modern_cc_2015_2022.jsonl"
    train_path = REPO_ROOT / "data" / "public" / "train_modern_cc_disjoint.jsonl"
    manifest = build_stage1_manifest(eval_path, train_path, git_commit="testsha")
    assert json.loads(json.dumps(manifest))["corpora"]["disjoint_verified"] is True
    assert manifest["eval_prompts"]["count"] == 30
    assert manifest["reasoning_suite"]["count"] == 50
    assert manifest["thresholds"]["human_min_decisive_preference_rate"] == 0.65

    audit = sample_stage1_pair_audit(train_path, seed=42)
    assert audit["total_audited"] == 30
    assert audit["reasoning_replay_audit"]["valid_count"] == 9
