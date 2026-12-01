"""Unified v0.2.0 sweep orchestrator wiring corpus, 3-seed CI, GSM8K-50, TTT, and 70/30 DPO."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from stylebench.benchmark import compare_corpora, load_jsonl
from stylebench.corpus import assert_disjoint_splits, load_modern_corpus
from stylebench.stats import DEFAULT_SEEDS, aggregate_seed_runs
from stylebench.train.reasoning_eval import EXTENDED_REASONING_SUITE, RECOMMENDED_MAX_NEW_TOKENS
from stylebench.train.replay import build_reasoning_replay_pairs, mix_style_and_reasoning_pairs
from stylebench.train.ttt import gentle_ttt_sweep_configs


@dataclass(frozen=True)
class V02SweepPlan:
    """Validated, reproducible v0.2.0 experiment plan ready for Colab L4 execution."""

    seeds: tuple[int, ...]
    eval_doc_count: int
    reasoning_question_count: int
    max_new_tokens: int
    ttt_configs: list[dict[str, float | int]]
    dpo_total_pairs: int
    dpo_replay_pairs: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_v02_sweep_plan(
    eval_corpus_path: Path,
    *,
    modern_strict: bool = False,
    train_corpus_path: Path | None = None,
) -> V02SweepPlan:
    """Validate corpus splits, gentle TTT grid, 50-item GSM8K suite, and 70/30 DPO mix."""
    eval_records = (
        load_modern_corpus(eval_corpus_path) if modern_strict else load_jsonl(eval_corpus_path)
    )
    if train_corpus_path is not None:
        train_records = (
            load_modern_corpus(train_corpus_path)
            if modern_strict
            else load_jsonl(train_corpus_path)
        )
        assert_disjoint_splits(train_records, eval_records)

    # Validate 70/30 replay mixer readiness (35 style + 15 reasoning = 50 pairs).
    stub_style = [
        {"id": f"st_{i}", "prompt": f"Prompt {i}", "chosen": "human", "rejected": "slop"}
        for i in range(40)
    ]
    mixed = mix_style_and_reasoning_pairs(
        stub_style,
        build_reasoning_replay_pairs(count=15, seed=DEFAULT_SEEDS[0]),
        style_ratio=0.70,
        total_pairs=50,
        seed=DEFAULT_SEEDS[0],
    )
    n_replay = sum(1 for row in mixed if row["group"] == "reasoning_replay")

    return V02SweepPlan(
        seeds=DEFAULT_SEEDS,
        eval_doc_count=len(eval_records),
        reasoning_question_count=len(EXTENDED_REASONING_SUITE),
        max_new_tokens=RECOMMENDED_MAX_NEW_TOKENS,
        ttt_configs=[cfg.to_dict() for cfg in gentle_ttt_sweep_configs()],
        dpo_total_pairs=len(mixed),
        dpo_replay_pairs=n_replay,
    )


def run_dry_benchmark(
    human_path: Path,
    ai_path: Path,
) -> dict[str, object]:
    """Run CPU stylometry comparison + 3-seed bootstrap aggregation preview."""
    human_records = load_jsonl(human_path)
    ai_records = load_jsonl(ai_path)
    report = compare_corpora(human_records, ai_records)

    # Preview 3-seed CI formatting across per-document metrics.
    doc_burst = [m.cv_burstiness for m in report.ai_metrics]
    doc_cliche = [m.cliche_per_1k_words for m in report.ai_metrics]
    seed_like = [
        {
            "cv_burstiness": doc_burst[i % len(doc_burst)],
            "cliche_per_1k": doc_cliche[i % len(doc_cliche)],
        }
        for i in range(len(DEFAULT_SEEDS))
    ]
    ci_summary = {k: v.format_ci() for k, v in aggregate_seed_runs(seed_like).items()}
    return {
        "human_docs": report.human_doc_count,
        "ai_docs": report.ai_doc_count,
        "ci_preview": ci_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or dry-run the v0.2.0 sweep plan.")
    parser.add_argument(
        "--eval-corpus",
        default="data/public/human_public_domain.jsonl",
        help="Evaluation JSONL corpus path.",
    )
    parser.add_argument(
        "--ai-corpus",
        default="data/public/ai_rlhf_baseline.jsonl",
        help="AI baseline JSONL corpus path for CPU dry-run.",
    )
    parser.add_argument("--modern-strict", action="store_true", help="Enforce 2005-2022 CC0/CC-BY.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan + CPU dry-run JSON.")
    args = parser.parse_args(argv)

    plan = build_v02_sweep_plan(Path(args.eval_corpus), modern_strict=args.modern_strict)
    payload: dict[str, object] = {"plan": plan.to_dict()}
    if args.dry_run:
        payload["dry_run"] = run_dry_benchmark(Path(args.eval_corpus), Path(args.ai_corpus))

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
