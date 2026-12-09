"""Frozen v0.3.0 experimental contract, manifest builder, and Stage 1 pair audit."""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from stylebench.corpus import (
    assert_disjoint_splits,
    load_modern_corpus,
    summarize_corpus_provenance,
)
from stylebench.train.reasoning_eval import (
    EXTENDED_REASONING_SUITE,
    RECOMMENDED_MAX_NEW_TOKENS,
    check_reasoning_answer,
)
from stylebench.train.replay import build_reasoning_replay_pairs

CONTRACT_VERSION = "v0.3.0-stage1"
ESSAY_SYSTEM_PROMPT = "You are a thoughtful essayist. Respond with plain prose paragraphs only."
REASONING_SYSTEM_PROMPT = "Answer concisely and follow formatting exactly."

DECODING_PROTOCOL: dict[str, dict[str, Any]] = {
    "essay": {
        "do_sample": True,
        "temperature": 0.75,
        "top_p": 0.92,
        "max_new_tokens": 260,
    },
    "reasoning": {
        "do_sample": False,
        "max_new_tokens": RECOMMENDED_MAX_NEW_TOKENS,
    },
}

TRAINING_SEEDS: tuple[int, ...] = (42,)
GENERATION_SEEDS: tuple[int, ...] = (42, 1337, 2026)

PREREGISTERED_THRESHOLDS: dict[str, Any] = {
    "human_primary_endpoint": "overall_preference_for_naturalness",
    "human_secondary_endpoints": ["specificity", "sentence_flow"],
    "human_total_pairs": 30,
    "human_min_decisive_pairs": 20,
    "human_min_decisive_preference_rate": 0.65,
    "gsm8k_total_questions": len(EXTENDED_REASONING_SUITE),
    "gsm8k_max_drop_questions": 2,
}


def format_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    model_id: str,
) -> str:
    """Apply chat template with explicit model-family handling (no inspect.signature)."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if "qwen3" in model_id.lower():
        try:
            return str(tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs))
        except TypeError:
            pass
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _resolve_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def build_stage1_manifest(
    eval_corpus_path: Path,
    train_corpus_path: Path,
    *,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Build and verify the frozen Stage 1 machine-readable experimental manifest."""
    eval_recs = load_modern_corpus(eval_corpus_path)
    train_recs = load_modern_corpus(train_corpus_path)
    assert_disjoint_splits(train_recs, eval_recs)

    eval_prompts = [
        {"id": rec.id, "prompt": f"Write a 180-word essay discussing: {rec.source['work']}"}
        for rec in eval_recs
    ]
    gsm8k_items = [
        {"id": q.id, "prompt": q.prompt, "expected_answer": q.expected_answer}
        for q in EXTENDED_REASONING_SUITE
    ]

    return {
        "contract_version": CONTRACT_VERSION,
        "git_commit": git_commit or _resolve_git_commit(),
        "system_prompts": {
            "essay": ESSAY_SYSTEM_PROMPT,
            "reasoning": REASONING_SYSTEM_PROMPT,
        },
        "decoding": DECODING_PROTOCOL,
        "seeds": {
            "training_seeds": list(TRAINING_SEEDS),
            "generation_seeds": list(GENERATION_SEEDS),
        },
        "thresholds": PREREGISTERED_THRESHOLDS,
        "corpora": {
            "eval": asdict(summarize_corpus_provenance(eval_recs)),
            "train": asdict(summarize_corpus_provenance(train_recs)),
            "disjoint_verified": True,
        },
        "eval_prompts": {
            "count": len(eval_prompts),
            "sha256": _sha256_json(eval_prompts),
            "ids": [item["id"] for item in eval_prompts],
        },
        "reasoning_suite": {
            "count": len(gsm8k_items),
            "sha256": _sha256_json(gsm8k_items),
        },
    }


def sample_stage1_pair_audit(
    train_corpus_path: Path,
    *,
    seed: int = 42,
    style_sample_size: int = 21,
    replay_sample_size: int = 9,
) -> dict[str, Any]:
    """Sample 30 items (21 style chosen + 9 replay pairs) for Stage 1 quality inspection."""
    train_recs = load_modern_corpus(train_corpus_path)
    style_pool = train_recs[4:204]
    if len(style_pool) < style_sample_size:
        raise ValueError(f"Expected >= {style_sample_size} style records, got {len(style_pool)}.")

    rng = random.Random(seed)
    sampled_style = rng.sample(style_pool, k=style_sample_size)
    replay_pool = build_reasoning_replay_pairs(count=86, seed=seed)
    sampled_replay = rng.sample(replay_pool, k=replay_sample_size)

    prefix_re = re.compile(r"^(?:Summary|Introduction|Background|Abstract)\s*:", re.IGNORECASE)
    style_rows = []
    style_flags = {"short_under_100_words": 0, "boilerplate_prefix": 0, "missing_work": 0}
    for rec in sampled_style:
        words = len(rec.text.split())
        has_prefix = bool(prefix_re.match(rec.text.strip()))
        work = str(rec.source.get("work", "")).strip()
        if words < 100:
            style_flags["short_under_100_words"] += 1
        if has_prefix:
            style_flags["boilerplate_prefix"] += 1
        if not work:
            style_flags["missing_work"] += 1
        style_rows.append(
            {
                "id": rec.id,
                "year": rec.source.get("year"),
                "words": words,
                "work": work,
                "boilerplate_prefix": has_prefix,
                "preview": rec.text[:160],
            }
        )

    replay_rows = []
    replay_valid = 0
    for pair in sampled_replay:
        chosen_ok = check_reasoning_answer(pair["chosen"], pair["chosen"].split("####")[-1].strip())
        rejected_matches = check_reasoning_answer(
            pair["rejected"], pair["chosen"].split("####")[-1].strip()
        )
        ok = chosen_ok and not rejected_matches
        if ok:
            replay_valid += 1
        replay_rows.append(
            {
                "id": pair["id"],
                "prompt": pair["prompt"],
                "chosen": pair["chosen"],
                "rejected": pair["rejected"],
                "valid_preference": ok,
            }
        )

    return {
        "seed": seed,
        "total_audited": style_sample_size + replay_sample_size,
        "style_chosen_audit": {
            "count": len(style_rows),
            "flags": style_flags,
            "samples": style_rows,
        },
        "reasoning_replay_audit": {
            "count": len(replay_rows),
            "valid_count": replay_valid,
            "samples": replay_rows,
        },
        "note": (
            "Rejected style completions are generated on-policy on GPU in Stage 3 "
            "and must be spot-audited before Stage 3 training."
        ),
    }
