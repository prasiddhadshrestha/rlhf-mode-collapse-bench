"""Modern pre-ChatGPT corpus validation, provenance tracking, and split-disjointness guards."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from stylebench.benchmark import load_jsonl
from stylebench.schemas import DocumentRecord

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "cc0",
        "cc-by",
        "cc-by-4.0",
        "cc-by-3.0",
        "mit",
        "public domain",
    }
)


@dataclass(frozen=True)
class CorpusProvenance:
    """Summary provenance and integrity report for a validated corpus."""

    count: int
    min_year: int
    max_year: int
    licenses: dict[str, int]
    fingerprint_sha256: str


def normalize_text_hash(text: str) -> str:
    """Compute a whitespace-normalized SHA-256 digest for deduplication and split checks."""
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _is_allowed_license(raw_license: str) -> bool:
    lowered = raw_license.strip().lower()
    return any(lowered == lic or lowered.startswith(lic) for lic in ALLOWED_LICENSES)


def load_modern_corpus(
    path: Path,
    min_year: int = 2005,
    max_year: int = 2022,
    min_words: int = 80,
) -> list[DocumentRecord]:
    """Load a JSONL corpus and enforce pre-Nov-2022 year and permissive license metadata."""
    records = load_jsonl(path)
    seen_hashes: set[str] = set()

    for rec in records:
        word_count = len(rec.text.split())
        if word_count < min_words:
            raise ValueError(
                f"Record {rec.id!r} too short ({word_count} words < {min_words}) in {path}"
            )

        src = rec.source
        year = src.get("year")
        if not isinstance(year, int) or not (min_year <= year <= max_year):
            raise ValueError(
                f"Record {rec.id!r} year {year!r} outside allowed [{min_year}, {max_year}]"
            )

        lic = str(src.get("license", ""))
        if not _is_allowed_license(lic):
            raise ValueError(f"Record {rec.id!r} has non-permissive/missing license: {lic!r}")

        digest = normalize_text_hash(rec.text)
        if digest in seen_hashes:
            raise ValueError(f"Duplicate normalized prose detected for record {rec.id!r}")
        seen_hashes.add(digest)

    return records


def assert_disjoint_splits(
    train_records: list[DocumentRecord],
    eval_records: list[DocumentRecord],
) -> None:
    """Raise ValueError if any record ID or normalized text overlaps between splits."""
    train_ids = {r.id for r in train_records}
    eval_ids = {r.id for r in eval_records}
    id_overlap = sorted(train_ids & eval_ids)
    if id_overlap:
        raise ValueError(f"Train/eval ID overlap detected: {id_overlap}")

    train_hashes = {normalize_text_hash(r.text) for r in train_records}
    eval_hashes = {normalize_text_hash(r.text): r.id for r in eval_records}
    text_overlap = sorted(eval_hashes[h] for h in (train_hashes & set(eval_hashes)))
    if text_overlap:
        raise ValueError(f"Train/eval text hash overlap detected: {text_overlap}")


def summarize_corpus_provenance(records: list[DocumentRecord]) -> CorpusProvenance:
    """Compute year bounds, license counts, and deterministic corpus SHA-256 fingerprint."""
    if not records:
        raise ValueError("Cannot summarize empty corpus.")
    years = [int(r.source["year"]) for r in records if isinstance(r.source.get("year"), int)]
    if len(years) != len(records):
        raise ValueError("All records must have integer source.year for provenance summary.")

    lic_counts = Counter(str(r.source.get("license", "unknown")) for r in records)
    combined = "\n".join(sorted(normalize_text_hash(r.text) for r in records))
    fingerprint = hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]

    return CorpusProvenance(
        count=len(records),
        min_year=min(years),
        max_year=max(years),
        licenses=dict(sorted(lic_counts.items())),
        fingerprint_sha256=fingerprint,
    )
