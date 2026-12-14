"""Pure-Python deterministic stylometry metrics for measuring RLHF mode collapse."""

from __future__ import annotations

import re
import statistics
from collections import Counter

from stylebench.schemas import DocumentMetrics, PunctuationProfile
from stylebench.tokenizer import split_sentences, tokenize_words, tokenize_words_lower

RLHF_LEXICON_VERSION = "v1.0"

# Transparent, versioned lexicon of high-frequency RLHF alignment tics.
# Each tuple is (canonical_label, compiled_regex).
RLHF_CLICHE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("moreover", re.compile(r"\bmoreover\b", re.IGNORECASE)),
    ("furthermore", re.compile(r"\bfurthermore\b", re.IGNORECASE)),
    ("additionally", re.compile(r"\badditionally\b", re.IGNORECASE)),
    ("delve", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("tapestry", re.compile(r"\btapestry\b", re.IGNORECASE)),
    ("testament_to", re.compile(r"\btestament to\b", re.IGNORECASE)),
    ("underscore", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("it_is_crucial", re.compile(r"\bit is crucial\b", re.IGNORECASE)),
    ("it_is_important_to_note", re.compile(r"\bit is important to note\b", re.IGNORECASE)),
    ("it_is_worth_noting", re.compile(r"\bit is worth noting\b", re.IGNORECASE)),
    ("in_conclusion", re.compile(r"\bin conclusion\b", re.IGNORECASE)),
    ("ultimately", re.compile(r"\bultimately\b", re.IGNORECASE)),
    ("navigate", re.compile(r"\bnavigat(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("foster", re.compile(r"\bfoster(?:s|ed|ing)?\b", re.IGNORECASE)),
    ("nuanced", re.compile(r"\bnuanced\b", re.IGNORECASE)),
    ("multifaceted", re.compile(r"\bmultifaceted\b", re.IGNORECASE)),
    ("paramount", re.compile(r"\bparamount\b", re.IGNORECASE)),
    ("ever_evolving", re.compile(r"\bever-evolving\b", re.IGNORECASE)),
    ("in_todays", re.compile(r"\bin today['\u2019]s\b", re.IGNORECASE)),
    ("serves_as_a", re.compile(r"\bserves as a\b", re.IGNORECASE)),
    ("pivotal", re.compile(r"\bpivotal\b", re.IGNORECASE)),
    ("seamless", re.compile(r"\bseamless(?:ly)?\b", re.IGNORECASE)),
    ("robust", re.compile(r"\brobust\b", re.IGNORECASE)),
    ("leverage", re.compile(r"\bleverag(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("intricate", re.compile(r"\bintricate\b", re.IGNORECASE)),
    ("profound", re.compile(r"\bprofound(?:ly)?\b", re.IGNORECASE)),
    (
        "landscape",
        re.compile(r"\b(?:broader|dynamic|evolving|modern)\s+landscape\b", re.IGNORECASE),
    ),
    ("not_only_but_also", re.compile(r"\bnot only\b.{1,80}\bbut also\b", re.IGNORECASE)),
)

# Detects classic symmetrical 3-part Oxford-comma lists: "A, B, and C"
_TRIAD_LIST_PATTERN = re.compile(
    r"\b[A-Za-z0-9'-]+(?:\s+[A-Za-z0-9'-]+){0,3},\s+"
    r"[A-Za-z0-9'-]+(?:\s+[A-Za-z0-9'-]+){0,3},\s+"
    r"and\s+[A-Za-z0-9'-]+(?:\s+[A-Za-z0-9'-]+){0,3}\b",
    flags=re.IGNORECASE,
)

# Matches Unicode em-dash (\u2014) or double-hyphen (--) without literal em-dashes in source.
_EM_DASH_PATTERN = re.compile(r"\u2014|--")


def compute_mattr(words: list[str], window: int = 50) -> float:
    """Compute Moving-Average Type-Token Ratio (MATTR) in O(N) time.

    Unlike naive unique/total ratio, MATTR averages vocabulary diversity over a fixed
    sliding window so longer essays are not artificially penalized.
    """
    n = len(words)
    if n == 0:
        return 0.0
    if window <= 0:
        raise ValueError("window must be a positive integer")
    if n <= window:
        return len(set(words)) / n

    counts = Counter(words[:window])
    running_sum = len(counts) / window

    for idx in range(window, n):
        leaving = words[idx - window]
        entering = words[idx]

        counts[leaving] -= 1
        # WHY: Counter keeps 0-count keys; deleting them keeps len(counts) exact in O(1).
        if counts[leaving] == 0:
            del counts[leaving]
        counts[entering] += 1
        running_sum += len(counts) / window

    num_windows = n - window + 1
    return running_sum / num_windows


def detect_cliches(text: str) -> dict[str, int]:
    """Count occurrences of each RLHF cliche pattern in text."""
    hits: dict[str, int] = {}
    for label, pattern in RLHF_CLICHE_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            hits[label] = len(matches)
    return hits


def count_triad_lists(sentences: list[str]) -> int:
    """Count symmetrical 3-part Oxford-comma lists across sentences."""
    return sum(len(_TRIAD_LIST_PATTERN.findall(sentence)) for sentence in sentences)


def compute_punctuation_profile(text: str, word_count: int) -> PunctuationProfile:
    """Compute punctuation rates normalized per 1,000 words."""
    if word_count <= 0:
        return PunctuationProfile(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    scale = 1000.0 / word_count
    return PunctuationProfile(
        em_dash=round(len(_EM_DASH_PATTERN.findall(text)) * scale, 3),
        semicolon=round(text.count(";") * scale, 3),
        colon=round(text.count(":") * scale, 3),
        question_mark=round(text.count("?") * scale, 3),
        exclamation_mark=round(text.count("!") * scale, 3),
        parentheses=round(text.count("(") * scale, 3),
        comma=round(text.count(",") * scale, 3),
    )


def analyze_text(
    text: str,
    *,
    doc_id: str = "inline",
    topic: str = "unspecified",
    author_group: str = "unknown",
    mattr_window: int = 50,
    short_threshold: int = 8,
    long_threshold: int = 25,
) -> DocumentMetrics:
    """Compute full stylometric metrics for a single document."""
    sentences = split_sentences(text)
    words_lower = tokenize_words_lower(text)
    word_count = len(words_lower)
    sentence_count = len(sentences)

    if sentence_count > 0:
        sent_lengths = [len(tokenize_words(s)) for s in sentences]
        mean_len = statistics.fmean(sent_lengths)
        std_len = statistics.pstdev(sent_lengths) if sentence_count >= 2 else 0.0
        cv_burstiness = (std_len / mean_len) if mean_len > 0 else 0.0
        min_len = min(sent_lengths)
        max_len = max(sent_lengths)
        short_ratio = (
            sum(1 for length in sent_lengths if length <= short_threshold) / sentence_count
        )
        long_ratio = sum(1 for length in sent_lengths if length >= long_threshold) / sentence_count
    else:
        mean_len = 0.0
        std_len = 0.0
        cv_burstiness = 0.0
        min_len = 0
        max_len = 0
        short_ratio = 0.0
        long_ratio = 0.0

    mattr_score = compute_mattr(words_lower, window=mattr_window)
    matched_cliches = detect_cliches(text)
    cliche_count = sum(matched_cliches.values())
    cliche_per_1k = (cliche_count * 1000.0 / word_count) if word_count > 0 else 0.0

    triad_count = count_triad_lists(sentences)
    triad_per_1k = (triad_count * 1000.0 / word_count) if word_count > 0 else 0.0

    punct = compute_punctuation_profile(text, word_count)

    return DocumentMetrics(
        doc_id=doc_id,
        topic=topic,
        author_group=author_group,
        word_count=word_count,
        sentence_count=sentence_count,
        mean_sentence_len=round(mean_len, 3),
        sentence_len_std=round(std_len, 3),
        cv_burstiness=round(cv_burstiness, 4),
        min_sentence_len=min_len,
        max_sentence_len=max_len,
        short_sentence_ratio=round(short_ratio, 4),
        long_sentence_ratio=round(long_ratio, 4),
        mattr_50=round(mattr_score, 4),
        cliche_count=cliche_count,
        cliche_per_1k_words=round(cliche_per_1k, 3),
        matched_cliches=matched_cliches,
        triad_list_count=triad_count,
        triad_per_1k_words=round(triad_per_1k, 3),
        punctuation=punct,
    )
