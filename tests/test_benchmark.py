"""Unit tests for corpus loading, Cohen's d calculation, and comparison reporting."""

from pathlib import Path

import pytest

from stylebench.benchmark import (
    compare_corpora,
    compute_cohens_d,
    format_markdown_report,
    load_jsonl,
)
from stylebench.schemas import DocumentRecord


def test_cohens_d_known_separation() -> None:
    # Group A mean=10, var=1; Group B mean=12, var=1 -> pooled SD=1 -> d = +2.0
    a = [9.0, 10.0, 11.0]
    b = [11.0, 12.0, 13.0]
    assert compute_cohens_d(a, b) == pytest.approx(2.0)
    assert compute_cohens_d(b, a) == pytest.approx(-2.0)


def test_cohens_d_zero_variance_returns_zero() -> None:
    assert compute_cohens_d([5.0, 5.0], [5.0, 5.0]) == 0.0
    assert compute_cohens_d([5.0], [10.0, 12.0]) == 0.0


def test_compare_corpora_end_to_end() -> None:
    human = [
        DocumentRecord("h1", "t1", "human", "Short. " + " ".join(["w"] * 28) + ". Quick one."),
        DocumentRecord("h2", "t2", "human", "Wait! " + " ".join(["x"] * 26) + ". Done now."),
    ]
    ai = [
        DocumentRecord(
            "a1",
            "t1",
            "ai",
            "Moreover, it is crucial to examine balance, clarity, and structure in essays. "
            "Furthermore, thoughtful pacing supports reading, writing, and clear argument.",
        ),
        DocumentRecord(
            "a2",
            "t2",
            "ai",
            "Additionally, it is important to note that systems require speed, rigor, and trust. "
            "Ultimately, disciplined habits foster focus, patience, and steady output.",
        ),
    ]
    report = compare_corpora(human, ai)
    by_metric = {row.metric: row for row in report.comparisons}
    assert by_metric["cv_burstiness"].cohens_d < 0
    assert by_metric["cliche_per_1k_words"].cohens_d > 0

    md = format_markdown_report(report)
    assert "| `cv_burstiness` |" in md
    assert "| `cliche_per_1k_words` |" in md


def test_load_jsonl_rejects_malformed_or_missing_text(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_jsonl(bad_json)

    no_text = tmp_path / "no_text.jsonl"
    no_text.write_text('{"id": "x1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required 'text' field"):
        load_jsonl(no_text)
