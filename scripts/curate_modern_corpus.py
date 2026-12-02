"""Curate sanitized pre-Nov-2022 CC-BY-4.0 non-Wikipedia prose splits via PLOS API."""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from stylebench.corpus import (
    assert_disjoint_splits,
    load_modern_corpus,
    summarize_corpus_provenance,
)
from stylebench.v02_runner import build_v02_sweep_plan

ROOT = Path(__file__).resolve().parent.parent
EVAL_OUT = ROOT / "data" / "public" / "modern_cc_2015_2022.jsonl"
TRAIN_OUT = ROOT / "data" / "public" / "train_modern_cc_disjoint.jsonl"

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_HEADER_NOISE_RE = re.compile(
    r"^(?:background|methods|methodology|results|conclusions?|introduction|objective|purpose)\s*:\s*",
    re.IGNORECASE,
)
_JARGON_STAT_RE = re.compile(r"\b(?:p\s*[<=>]\s*0?\.\d+|et\s+al\.|ci\s*=|n\s*=\s*\d+)\b", re.I)


def _sanitize_prose(raw_parts: list[str]) -> str | None:
    """Apply strict sanitation: strip HTML/section headers, broken parens, and incomplete text."""
    joined = " ".join(raw_parts)
    text = html.unescape(_TAG_RE.sub("", joined))
    # Strip boilerplate structured-abstract headers without dropping sentence content
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    cleaned_sents: list[str] = []
    for s in sentences:
        s = _HEADER_NOISE_RE.sub("", s).strip()
        s = _WS_RE.sub(" ", s)
        if not s or len(s.split()) < 5:
            continue
        if s[-1] not in ".!?":
            continue
        if s.count("(") != s.count(")") or s.count("[") != s.count("]"):
            continue
        cleaned_sents.append(s)

    if len(cleaned_sents) < 4:
        return None
    final = " ".join(cleaned_sents)
    if len(final.split()) < 100:
        return None
    if _JARGON_STAT_RE.search(final):
        return None
    return final


def _fetch_plos_batch(query: str, rows: int) -> list[dict]:
    url = "https://api.plos.org/search?" + urllib.parse.urlencode(
        {
            "q": query,
            "fl": "id,title_display,publication_date,abstract,journal",
            "rows": rows,
            "wt": "json",
        }
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "stylebench-curator/0.2 "
                "(https://github.com/prasiddhadshrestha/rlhf-mode-collapse-bench)"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        data = json.loads(r.read().decode("utf-8"))
    return list(data["response"]["docs"])


def main() -> None:
    query = (
        "publication_date:[2016-01-01T00:00:00Z TO 2022-10-31T23:59:59Z] "
        "AND doc_type:full "
        'AND (subject:"Social sciences" OR subject:"Psychology" '
        'OR subject:"Education" OR subject:"Economics" OR subject:"Public policy")'
    )
    docs = _fetch_plos_batch(query, rows=800)

    records: list[dict] = []
    seen_ids: set[str] = set()
    for d in docs:
        doi = str(d.get("id", "")).strip()
        if not doi or doi in seen_ids:
            continue
        raw_abs = d.get("abstract") or []
        if not isinstance(raw_abs, list) or not raw_abs:
            continue
        clean = _sanitize_prose([str(x) for x in raw_abs])
        if clean is None:
            continue
        pub_year = int(str(d.get("publication_date", "2020"))[:4])
        if not (2016 <= pub_year <= 2022):
            continue
        seen_ids.add(doi)
        records.append(
            {
                "id": f"plos_{len(records) + 1:04d}",
                "topic": "social_and_policy_prose",
                "author_group": "human_modern_cc",
                "text": clean,
                "source": {
                    "author": str(d.get("journal") or "PLOS ONE Contributors"),
                    "work": str(d.get("title_display") or doi),
                    "year": pub_year,
                    "license": "CC-BY-4.0",
                    "doi": doi,
                    "url": f"https://doi.org/{doi}",
                },
            }
        )
        if len(records) >= 330:
            break

    if len(records) < 130:
        raise RuntimeError(f"Only {len(records)} clean records passed strict sanitation.")

    eval_rows = records[:30]
    train_rows = records[30:]

    EVAL_OUT.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")
    TRAIN_OUT.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    eval_recs = load_modern_corpus(EVAL_OUT)
    train_recs = load_modern_corpus(TRAIN_OUT)
    assert_disjoint_splits(train_recs, eval_recs)

    print("EVAL_PROVENANCE:", summarize_corpus_provenance(eval_recs))
    print("TRAIN_PROVENANCE:", summarize_corpus_provenance(train_recs))
    plan = build_v02_sweep_plan(EVAL_OUT, modern_strict=True, train_corpus_path=TRAIN_OUT)
    print("V02_SWEEP_PLAN:", plan.to_dict())


if __name__ == "__main__":
    main()
