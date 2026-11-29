"""Privacy and copyright firewall tests ensuring private/external data cannot enter Git."""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gitignore_blocks_private_and_external_corpora() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/private/" in gitignore
    assert "data/external/" in gitignore

    for probe in ("data/private/personal_draft.jsonl", "data/external/copyrighted.jsonl"):
        result = subprocess.run(
            ["git", "check-ignore", probe],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"Expected Git to ignore {probe}"


def test_no_private_files_tracked_by_git() -> None:
    result = subprocess.run(
        ["git", "ls-files", "data/private", "data/external"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""
