"""Curate verifiable pre-Nov-2022 CC-BY-SA prose splits via MediaWiki oldid API."""

from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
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

EVAL_TOPICS: list[tuple[str, str, str]] = [
    ("wiki_apollo_11", "Apollo_11", "space_history"),
    ("wiki_coffee", "Coffee", "food_and_culture"),
    ("wiki_bicycle", "Bicycle", "mechanical_design"),
    ("wiki_typography", "Typography", "visual_craft"),
    ("wiki_bridges", "Suspension_bridge", "structural_engineering"),
    ("wiki_jazz", "Jazz", "music_history"),
    ("wiki_clock", "Pendulum_clock", "timekeeping"),
    ("wiki_bread", "Sourdough", "fermentation_craft"),
    ("wiki_aurora", "Aurora", "atmospheric_physics"),
    ("wiki_library", "Library_of_Alexandria", "ancient_history"),
]

TRAIN_TOPICS: list[tuple[str, str, str]] = [
    ("wiki_espresso", "Espresso", "food_and_culture"),
    ("wiki_lighthouse", "Lighthouse", "maritime_engineering"),
    ("wiki_violin", "Violin", "instrument_craft"),
    ("wiki_glacier", "Glacier", "earth_science"),
    ("wiki_printing", "Printing_press", "media_history"),
    ("wiki_compass", "Compass", "navigation"),
    ("wiki_origami", "Origami", "paper_geometry"),
    ("wiki_tea", "Tea", "botany_and_culture"),
    ("wiki_subway", "London_Underground", "urban_transit"),
    ("wiki_coral", "Coral_reef", "marine_ecology"),
    ("wiki_wind", "Wind_turbine", "energy_systems"),
    ("wiki_pottery", "Pottery", "ceramics_craft"),
    ("wiki_telescope", "Refracting_telescope", "optics_history"),
    ("wiki_chess", "Chess", "strategy_games"),
    ("wiki_canal", "Panama_Canal", "civil_engineering"),
]

_REF_BRACKET_RE = re.compile(r"\[\d+\]")
_WS_RE = re.compile(r"[ \t]+")


class _ParaExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_p = False
        self.in_sup = False
        self.buf: list[str] = []
        self.paras: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "p":
            self.in_p = True
            self.buf = []
        elif tag == "sup" and self.in_p:
            self.in_sup = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "sup":
            self.in_sup = False
        elif tag == "p" and self.in_p:
            self.in_p = False
            text = _WS_RE.sub(" ", html.unescape("".join(self.buf))).strip()
            text = _REF_BRACKET_RE.sub("", text).strip()
            if len(text.split()) >= 35:
                self.paras.append(text)

    def handle_data(self, data: str) -> None:
        if self.in_p and not self.in_sup:
            self.buf.append(data)


def _fetch_json(url: str) -> dict:
    headers = {
        "User-Agent": (
            "stylebench-curator/0.2 "
            "(https://github.com/prasiddhadshrestha/rlhf-mode-collapse-bench)"
        )
    }
    for attempt in range(4):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def _fetch_pre_chatgpt_prose(title: str) -> tuple[int, int, str]:
    rev_params = urllib.parse.urlencode(
        {
            "action": "query",
            "redirects": 1,
            "prop": "revisions",
            "titles": title,
            "rvlimit": 1,
            "rvstart": "2022-10-15T00:00:00Z",
            "rvdir": "older",
            "rvprop": "ids|timestamp",
            "format": "json",
        }
    )
    rev_data = _fetch_json(f"https://en.wikipedia.org/w/api.php?{rev_params}")
    page = next(iter(rev_data["query"]["pages"].values()))
    rev = page["revisions"][0]
    revid = int(rev["revid"])
    year = int(rev["timestamp"][:4])

    time.sleep(0.5)
    parse_params = urllib.parse.urlencode(
        {"action": "parse", "oldid": revid, "prop": "text", "format": "json"}
    )
    parsed = _fetch_json(f"https://en.wikipedia.org/w/api.php?{parse_params}")
    raw_html = parsed["parse"]["text"]["*"]
    time.sleep(0.5)

    parser = _ParaExtractor()
    parser.feed(raw_html)
    selected: list[str] = []
    words = 0
    for p in parser.paras:
        selected.append(p)
        words += len(p.split())
        if words >= 180:
            break
    if words < 90:
        raise RuntimeError(f"Insufficient clean prose for {title}: {words} words")
    return revid, year, "\n\n".join(selected)


def _write_split(items: list[tuple[str, str, str]], out_path: Path) -> None:
    rows = []
    for rec_id, title, topic in items:
        revid, year, prose = _fetch_pre_chatgpt_prose(title)
        rows.append(
            {
                "id": rec_id,
                "topic": topic,
                "author_group": "human_modern_cc",
                "text": prose,
                "source": {
                    "author": "Wikipedia Contributors",
                    "work": title.replace("_", " "),
                    "year": year,
                    "license": "CC-BY-SA-3.0",
                    "wikipedia_revid": revid,
                    "url": f"https://en.wikipedia.org/w/index.php?title={title}&oldid={revid}",
                },
            }
        )
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def main() -> None:
    _write_split(EVAL_TOPICS, EVAL_OUT)
    _write_split(TRAIN_TOPICS, TRAIN_OUT)

    eval_recs = load_modern_corpus(EVAL_OUT)
    train_recs = load_modern_corpus(TRAIN_OUT)
    assert_disjoint_splits(train_recs, eval_recs)

    print("EVAL_PROVENANCE:", summarize_corpus_provenance(eval_recs))
    print("TRAIN_PROVENANCE:", summarize_corpus_provenance(train_recs))
    plan = build_v02_sweep_plan(EVAL_OUT, modern_strict=True, train_corpus_path=TRAIN_OUT)
    print("V02_SWEEP_PLAN:", plan.to_dict())


if __name__ == "__main__":
    main()
