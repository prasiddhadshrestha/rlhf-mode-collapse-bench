"""Typed data containers for stylometry documents, metrics, and corpus comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DocumentRecord:
    """Single text record loaded from a JSONL corpus."""

    id: str
    topic: str
    author_group: str
    text: str
    source: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PunctuationProfile:
    """Punctuation occurrence rates normalized per 1,000 words."""

    em_dash: float
    semicolon: float
    colon: float
    question_mark: float
    exclamation_mark: float
    parentheses: float
    comma: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentMetrics:
    """Complete deterministic stylometric profile for one document."""

    doc_id: str
    topic: str
    author_group: str
    word_count: int
    sentence_count: int
    mean_sentence_len: float
    sentence_len_std: float
    cv_burstiness: float
    min_sentence_len: int
    max_sentence_len: int
    short_sentence_ratio: float
    long_sentence_ratio: float
    mattr_50: float
    cliche_count: int
    cliche_per_1k_words: float
    matched_cliches: dict[str, int]
    triad_list_count: int
    triad_per_1k_words: float
    punctuation: PunctuationProfile
    # Forward-compatible slot for Module 2/3 model metrics (perplexity, entropy, KL).
    extra: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricSummary:
    """Aggregate distribution statistics for one metric across a corpus."""

    mean: float
    median: float
    std: float
    min_val: float
    max_val: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonRow:
    """Side-by-side comparison between a human corpus and an AI/intervention corpus."""

    metric: str
    human_mean: float
    human_std: float
    ai_mean: float
    ai_std: float
    delta: float
    cohens_d: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkReport:
    """Full comparison report between two corpora."""

    human_group: str
    ai_group: str
    human_doc_count: int
    ai_doc_count: int
    comparisons: list[ComparisonRow]
    human_metrics: list[DocumentMetrics]
    ai_metrics: list[DocumentMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "human_group": self.human_group,
            "ai_group": self.ai_group,
            "human_doc_count": self.human_doc_count,
            "ai_doc_count": self.ai_doc_count,
            "comparisons": [row.to_dict() for row in self.comparisons],
            "human_metrics": [doc.to_dict() for doc in self.human_metrics],
            "ai_metrics": [doc.to_dict() for doc in self.ai_metrics],
        }
