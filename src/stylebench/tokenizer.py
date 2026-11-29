"""Deterministic, dependency-free sentence and word tokenization utilities."""

from __future__ import annotations

import re

_PLACEHOLDER_DOT = "<DOT>"

# Common English abbreviations that contain periods without ending a sentence.
_ABBREVIATIONS = (
    "Mr",
    "Mrs",
    "Ms",
    "Dr",
    "Prof",
    "Sr",
    "Jr",
    "St",
    "Rev",
    "Gen",
    "Col",
    "Lt",
    "Capt",
    "Hon",
    "vs",
    "etc",
    "Fig",
    "No",
    "Vol",
    "Inc",
    "Ltd",
    "Corp",
    "Co",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Aug",
    "Sept",
    "Oct",
    "Nov",
    "Dec",
)

_ABBREV_PATTERN = re.compile(
    r"\b(" + "|".join(_ABBREVIATIONS) + r")\.",
    flags=re.IGNORECASE,
)
# Multi-dot initialisms and Latin abbreviations: U.S., e.g., i.e., G.K., A.M., P.M.
_MULTI_DOT_PATTERN = re.compile(r"\b(?:[A-Za-z]\.){2,}")
# Single middle initial followed by capitalized surname, e.g., "Mark T. Twain"
_MIDDLE_INITIAL_PATTERN = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
# Decimal numbers like 3.14 or 0.05
_DECIMAL_PATTERN = re.compile(r"(?<=\d)\.(?=\d)")
# Ellipses: "..."
_ELLIPSIS_PATTERN = re.compile(r"\.{3,}")

# Sentence boundary: split ONLY on whitespace after terminal punctuation (and optional
# closing quote/bracket), using fixed-width lookbehind branches so quotes are never eaten.
_SENTENCE_SPLIT_PATTERN = re.compile(
    r'(?:(?<=[.!?])|(?<=[.!?]["\'\u201d\u2019\)\]]))\s+'
)

# Word tokens: alphabetic/alphanumeric core with optional internal apostrophe or hyphen.
_WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['\u2019-][A-Za-z0-9]+)*")


def _protect_dots(text: str) -> str:
    """Replace non-terminal periods with a safe sentinel before sentence splitting."""
    protected = _ELLIPSIS_PATTERN.sub(
        lambda m: _PLACEHOLDER_DOT * len(m.group(0)),
        text,
    )
    protected = _DECIMAL_PATTERN.sub(_PLACEHOLDER_DOT, protected)
    protected = _MULTI_DOT_PATTERN.sub(
        lambda m: m.group(0).replace(".", _PLACEHOLDER_DOT),
        protected,
    )
    protected = _ABBREV_PATTERN.sub(
        lambda m: m.group(1) + _PLACEHOLDER_DOT,
        protected,
    )
    protected = _MIDDLE_INITIAL_PATTERN.sub(
        lambda m: m.group(1) + _PLACEHOLDER_DOT,
        protected,
    )
    return protected


def split_sentences(text: str) -> list[str]:
    """Split text into clean, non-empty sentences while preserving abbreviations and decimals.

    Paragraph breaks (blank lines) are treated as hard boundaries so headings or
    short standalone lines are never merged into the next paragraph.
    """
    if not text or not text.strip():
        return []

    sentences: list[str] = []
    paragraphs = re.split(r"\n\s*\n+", text.strip())

    for raw_para in paragraphs:
        collapsed = re.sub(r"\s+", " ", raw_para).strip()
        if not collapsed:
            continue

        protected = _protect_dots(collapsed)
        chunks = _SENTENCE_SPLIT_PATTERN.split(protected)
        for chunk in chunks:
            restored = chunk.replace(_PLACEHOLDER_DOT, ".").strip()
            # Keep chunks that contain at least one alphanumeric word.
            if restored and tokenize_words(restored):
                sentences.append(restored)

    return sentences


def tokenize_words(text: str) -> list[str]:
    """Extract word tokens preserving internal apostrophes and hyphens."""
    if not text:
        return []
    return _WORD_PATTERN.findall(text)


def tokenize_words_lower(text: str) -> list[str]:
    """Extract lowercased word tokens with normalized ASCII apostrophes."""
    return [w.lower().replace("\u2019", "'") for w in tokenize_words(text)]
