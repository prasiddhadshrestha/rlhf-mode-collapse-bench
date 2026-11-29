"""CPU-runnable tests for Module 3: zero train/test leakage, TTT selection, IQ eval, notebook."""

import json
from pathlib import Path

import pytest

from stylebench.benchmark import load_jsonl
from stylebench.train.dpo import load_train_records
from stylebench.train.reasoning_eval import (
    REASONING_QUESTIONS,
    check_reasoning_answer,
    score_reasoning_batch,
)
from stylebench.train.runner import format_module3_markdown
from stylebench.train.ttt import select_ttt_layer_indices

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_train_and_heldout_corpora_have_zero_essay_overlap() -> None:
    heldout = load_jsonl(REPO_ROOT / "data" / "public" / "human_public_domain.jsonl")
    train_path = REPO_ROOT / "data" / "public" / "train_human_disjoint.jsonl"
    train = load_train_records(train_path)

    assert len(train) == 20
    heldout_works = {str(rec.source.get("work", "")) for rec in heldout}
    train_raw = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    train_works = {str(item["source"]["work"]) for item in train_raw}

    # Strict train/test hygiene: zero shared essay works between train and held-out sets.
    assert heldout_works.isdisjoint(train_works)


def test_select_ttt_layer_indices_for_qwen3_36_layers() -> None:
    assert select_ttt_layer_indices(36, stride=6, include_last=True) == [0, 6, 12, 18, 24, 30, 35]
    assert select_ttt_layer_indices(36, stride=6, include_last=False) == [0, 6, 12, 18, 24, 30]
    with pytest.raises(ValueError):
        select_ttt_layer_indices(0)


def test_reasoning_evaluator_parses_numbers_and_words() -> None:
    assert check_reasoning_answer("408", "408")
    assert check_reasoning_answer("The answer is 408.", "408")
    assert check_reasoning_answer("18.0", "18")
    assert not check_reasoning_answer("407", "408")
    assert check_reasoning_answer("No.", "no")
    assert check_reasoning_answer("Alice is tallest: Alice", "alice")
    assert not check_reasoning_answer("Yes", "no")

    perfect = {q.id: q.expected_answer for q in REASONING_QUESTIONS}
    scored = score_reasoning_batch(perfect)
    assert scored["correct"] == 10
    assert scored["accuracy"] == 1.0


def test_module3_notebook_valid_and_formatter_renders() -> None:
    nb_path = REPO_ROOT / "notebooks" / "module3_memory_ladder.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5

    dummy = {
        "model_id": "Qwen/Qwen3-4B",
        "tiers": {},
    }
    md = format_module3_markdown(dummy)
    assert "Module 3 Memory Ladder Shootout" in md
    assert "`cv_burstiness`" in md
