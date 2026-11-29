"""Corpus loader, statistical aggregator, and Human-vs-AI comparison engine."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable
from pathlib import Path

from stylebench.metrics import analyze_text
from stylebench.schemas import BenchmarkReport, ComparisonRow, DocumentMetrics, DocumentRecord

_METRIC_EXTRACTORS: tuple[tuple[str, Callable[[DocumentMetrics], float]], ...] = (
    ("mean_sentence_len", lambda m: m.mean_sentence_len),
    ("sentence_len_std", lambda m: m.sentence_len_std),
    ("cv_burstiness", lambda m: m.cv_burstiness),
    ("short_sentence_ratio", lambda m: m.short_sentence_ratio),
    ("long_sentence_ratio", lambda m: m.long_sentence_ratio),
    ("mattr_50", lambda m: m.mattr_50),
    ("cliche_per_1k_words", lambda m: m.cliche_per_1k_words),
    ("triad_per_1k_words", lambda m: m.triad_per_1k_words),
    ("punct.em_dash_per_1k", lambda m: m.punctuation.em_dash),
    ("punct.semicolon_per_1k", lambda m: m.punctuation.semicolon),
    ("punct.question_per_1k", lambda m: m.punctuation.question_mark),
    ("punct.comma_per_1k", lambda m: m.punctuation.comma),
)


def load_jsonl(path: Path) -> list[DocumentRecord]:
    """Load and validate a JSONL corpus file."""
    records: list[DocumentRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_num}: {exc}") from exc

            if not isinstance(payload, dict) or "text" not in payload:
                raise ValueError(f"Missing required 'text' field at {path}:{line_num}")

            records.append(
                DocumentRecord(
                    id=str(payload.get("id", f"doc_{line_num:03d}")),
                    topic=str(payload.get("topic", "unspecified")),
                    author_group=str(payload.get("author_group", path.stem)),
                    text=str(payload["text"]),
                    source=payload.get("source", {})
                    if isinstance(payload.get("source"), dict)
                    else {},
                )
            )

    if not records:
        raise ValueError(f"Corpus file is empty: {path}")
    return records


def compute_cohens_d(human_vals: list[float], ai_vals: list[float]) -> float:
    """Compute standardized effect size (AI mean minus Human mean over pooled SD).

    Positive d means the AI/intervention corpus scores higher than human prose.
    Negative d means the AI/intervention corpus collapsed lower than human prose.
    """
    n_h = len(human_vals)
    n_a = len(ai_vals)
    if n_h < 2 or n_a < 2:
        return 0.0

    var_h = statistics.variance(human_vals)
    var_a = statistics.variance(ai_vals)
    denom = n_h + n_a - 2
    pooled_var = ((n_h - 1) * var_h + (n_a - 1) * var_a) / denom
    if pooled_var <= 0.0:
        return 0.0

    pooled_sd = math.sqrt(pooled_var)
    return (statistics.fmean(ai_vals) - statistics.fmean(human_vals)) / pooled_sd


def compare_corpora(
    human_records: list[DocumentRecord],
    ai_records: list[DocumentRecord],
) -> BenchmarkReport:
    """Analyze both corpora and return per-metric summaries with Cohen's d effect sizes."""
    if not human_records or not ai_records:
        raise ValueError("Both human and AI corpora must contain at least one document.")

    human_metrics = [
        analyze_text(
            rec.text,
            doc_id=rec.id,
            topic=rec.topic,
            author_group=rec.author_group,
        )
        for rec in human_records
    ]
    ai_metrics = [
        analyze_text(
            rec.text,
            doc_id=rec.id,
            topic=rec.topic,
            author_group=rec.author_group,
        )
        for rec in ai_records
    ]

    rows: list[ComparisonRow] = []
    for metric_name, extractor in _METRIC_EXTRACTORS:
        h_vals = [extractor(m) for m in human_metrics]
        a_vals = [extractor(m) for m in ai_metrics]

        h_mean = statistics.fmean(h_vals)
        a_mean = statistics.fmean(a_vals)
        h_std = statistics.stdev(h_vals) if len(h_vals) >= 2 else 0.0
        a_std = statistics.stdev(a_vals) if len(a_vals) >= 2 else 0.0
        d_val = compute_cohens_d(h_vals, a_vals)

        rows.append(
            ComparisonRow(
                metric=metric_name,
                human_mean=round(h_mean, 3),
                human_std=round(h_std, 3),
                ai_mean=round(a_mean, 3),
                ai_std=round(a_std, 3),
                delta=round(a_mean - h_mean, 3),
                cohens_d=round(d_val, 3),
            )
        )

    return BenchmarkReport(
        human_group=human_records[0].author_group,
        ai_group=ai_records[0].author_group,
        human_doc_count=len(human_metrics),
        ai_doc_count=len(ai_metrics),
        comparisons=rows,
        human_metrics=human_metrics,
        ai_metrics=ai_metrics,
    )


def format_markdown_report(report: BenchmarkReport) -> str:
    """Format a BenchmarkReport as a clean GitHub-Flavored Markdown table."""
    lines = [
        f"# Stylometry Comparison: `{report.human_group}` (n={report.human_doc_count}) "
        f"vs. `{report.ai_group}` (n={report.ai_doc_count})",
        "",
        "| Metric | Human Mean (+/- SD) | AI Mean (+/- SD) | Delta (AI - Human) | Cohen's d |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for row in report.comparisons:
        delta_str = f"{row.delta:+.3f}"
        d_str = f"{row.cohens_d:+.3f}"
        lines.append(
            f"| `{row.metric}` | {row.human_mean:.3f} (+/- {row.human_std:.3f}) "
            f"| {row.ai_mean:.3f} (+/- {row.ai_std:.3f}) | {delta_str} | {d_str} |"
        )
    lines.append("")
    lines.append(
        "*Interpretation: Negative Cohen's d on `cv_burstiness` / `sentence_len_std` indicates "
        "stylometric mode collapse toward flat sentence cadence; positive Cohen's d on "
        "`cliche_per_1k_words` / `triad_per_1k_words` indicates RLHF phrase inflation.*"
    )
    return "\n".join(lines)
