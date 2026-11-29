"""CLI smoke tests for inspect and compare subcommands."""

import json
from pathlib import Path

from stylebench.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_inspect_json(tmp_path: Path, capsys) -> None:
    sample = tmp_path / "draft.txt"
    sample.write_text(
        "Wait. This is a longer sentence with several distinct words.\n",
        encoding="utf-8",
    )

    code = main(["inspect", str(sample), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sentence_count"] == 2
    assert payload["word_count"] == 10


def test_cli_compare_public_dataset(tmp_path: Path, capsys) -> None:
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"

    code = main(
        [
            "compare",
            "--human",
            str(REPO_ROOT / "data" / "public" / "human_public_domain.jsonl"),
            "--ai",
            str(REPO_ROOT / "data" / "public" / "ai_rlhf_baseline.jsonl"),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "human_public_domain" in stdout
    assert out_json.exists()
    assert out_md.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["human_doc_count"] == 10
    assert data["ai_doc_count"] == 10
