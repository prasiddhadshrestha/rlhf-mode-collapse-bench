"""Command-line interface for stylebench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stylebench.benchmark import compare_corpora, format_markdown_report, load_jsonl
from stylebench.metrics import analyze_text


def _cmd_inspect(args: argparse.Namespace) -> int:
    target = Path(args.file)
    if not target.exists():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1

    text = target.read_text(encoding="utf-8")
    result = analyze_text(text, doc_id=target.stem, author_group="single_file")

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(f"Document: {target.name}")
    print(f"  Words: {result.word_count} | Sentences: {result.sentence_count}")
    print(
        f"  Sentence length: mean={result.mean_sentence_len:.2f}, "
        f"std={result.sentence_len_std:.2f}, cv_burstiness={result.cv_burstiness:.3f} "
        f"(min={result.min_sentence_len}, max={result.max_sentence_len})"
    )
    print(
        f"  Swing ratios: short(<=8w)={result.short_sentence_ratio:.2%}, "
        f"long(>=25w)={result.long_sentence_ratio:.2%}"
    )
    print(f"  Lexical richness (MATTR-50): {result.mattr_50:.4f}")
    print(
        f"  RLHF cliches: {result.cliche_count} total "
        f"({result.cliche_per_1k_words:.2f} / 1k words)"
    )
    if result.matched_cliches:
        top_hits = ", ".join(f"{k}={v}" for k, v in sorted(result.matched_cliches.items()))
        print(f"    Matched: {top_hits}")
    print(
        f"  3-part parallel lists: {result.triad_list_count} total "
        f"({result.triad_per_1k_words:.2f} / 1k words)"
    )
    p = result.punctuation
    print(
        f"  Punctuation (/1k words): em_dash={p.em_dash:.2f}, semicolon={p.semicolon:.2f}, "
        f"colon={p.colon:.2f}, question={p.question_mark:.2f}, comma={p.comma:.2f}"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    human_path = Path(args.human)
    ai_path = Path(args.ai)
    for path in (human_path, ai_path):
        if not path.exists():
            print(f"Error: corpus file not found: {path}", file=sys.stderr)
            return 1

    human_records = load_jsonl(human_path)
    ai_records = load_jsonl(ai_path)
    report = compare_corpora(human_records, ai_records)
    markdown = format_markdown_report(report)

    print(markdown)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(markdown + "\n", encoding="utf-8")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stylebench",
        description="Deterministic stylometry and RLHF mode collapse benchmark harness.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Analyze stylometric metrics for a single plain-text file.",
    )
    inspect_parser.add_argument("file", help="Path to a UTF-8 text file.")
    inspect_parser.add_argument("--json", action="store_true", help="Output raw JSON.")
    inspect_parser.set_defaults(func=_cmd_inspect)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare a human JSONL corpus against an AI/intervention JSONL corpus.",
    )
    compare_parser.add_argument("--human", required=True, help="Path to human JSONL corpus.")
    compare_parser.add_argument("--ai", required=True, help="Path to AI JSONL corpus.")
    compare_parser.add_argument("--out-json", help="Optional path to save full JSON telemetry.")
    compare_parser.add_argument("--out-md", help="Optional path to save Markdown report.")
    compare_parser.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
