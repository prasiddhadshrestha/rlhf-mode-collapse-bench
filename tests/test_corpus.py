"""Unit tests for v0.2.0 modern corpus provenance, anti-contamination, and split disjointness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stylebench.benchmark import load_jsonl
from stylebench.corpus import (
    assert_disjoint_splits,
    load_modern_corpus,
    summarize_corpus_provenance,
)
from stylebench.schemas import DocumentRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_prose(seed: str, words: int = 95) -> str:
    return " ".join(f"{seed}_w{i}" for i in range(words))


def test_load_modern_corpus_accepts_pre_2022_permissive_records(tmp_path: Path) -> None:
    corpus_path = tmp_path / "modern.jsonl"
    _write_jsonl(
        corpus_path,
        [
            {
                "id": "mod_01",
                "topic": "systems",
                "author_group": "human_modern",
                "text": _sample_prose("alpha"),
                "source": {"author": "A", "year": 2019, "license": "CC-BY-4.0"},
            },
            {
                "id": "mod_02",
                "topic": "ml",
                "author_group": "human_modern",
                "text": _sample_prose("beta"),
                "source": {"author": "B", "year": 2022, "license": "CC0"},
            },
        ],
    )
    records = load_modern_corpus(corpus_path)
    prov = summarize_corpus_provenance(records)
    assert prov.count == 2
    assert prov.min_year == 2019
    assert prov.max_year == 2022
    assert prov.licenses == {"CC-BY-4.0": 1, "CC0": 1}


def test_load_modern_corpus_rejects_post_2022_or_non_permissive(tmp_path: Path) -> None:
    bad_year = tmp_path / "bad_year.jsonl"
    _write_jsonl(
        bad_year,
        [
            {
                "id": "future_01",
                "text": _sample_prose("gamma"),
                "source": {"year": 2024, "license": "CC-BY-4.0"},
            }
        ],
    )
    with pytest.raises(ValueError, match="outside allowed"):
        load_modern_corpus(bad_year)

    bad_lic = tmp_path / "bad_lic.jsonl"
    _write_jsonl(
        bad_lic,
        [
            {
                "id": "closed_01",
                "text": _sample_prose("delta"),
                "source": {"year": 2020, "license": "All Rights Reserved"},
            }
        ],
    )
    with pytest.raises(ValueError, match="non-permissive"):
        load_modern_corpus(bad_lic)


def test_assert_disjoint_splits_catches_hash_duplicates(tmp_path: Path) -> None:
    p1 = tmp_path / "train.jsonl"
    p2 = tmp_path / "eval.jsonl"
    shared_text = _sample_prose("shared")
    _write_jsonl(
        p1,
        [{"id": "tr_1", "text": shared_text, "source": {"year": 2020, "license": "CC0"}}],
    )
    _write_jsonl(
        p2,
        [{"id": "ev_1", "text": f"  {shared_text}  ", "source": {"year": 2020, "license": "CC0"}}],
    )
    with pytest.raises(ValueError, match="text hash overlap"):
        assert_disjoint_splits(load_modern_corpus(p1), load_modern_corpus(p2))


def test_public_v1_splits_pass_strict_disjointness() -> None:
    train_path = REPO_ROOT / "data" / "public" / "train_human_disjoint.jsonl"
    train = [
        DocumentRecord(
            id=row["id"],
            topic=row["topic"],
            author_group=row["author_group"],
            text=row["chosen"],
            source=row.get("source", {}),
        )
        for row in (
            json.loads(line)
            for line in train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    ]
    heldout = load_jsonl(REPO_ROOT / "data" / "public" / "human_public_domain.jsonl")
    assert_disjoint_splits(train, heldout)
