"""Unit tests verifying mathematical invariants of stylometry metrics."""

import pytest

from stylebench.metrics import analyze_text, compute_mattr, detect_cliches


def test_uniform_sentences_yield_zero_burstiness() -> None:
    text = (
        "One two three four five six. "
        "Seven eight nine ten eleven twelve. "
        "Alpha beta gamma delta epsilon zeta."
    )
    m = analyze_text(text)
    assert m.sentence_count == 3
    assert m.mean_sentence_len == 6.0
    assert m.sentence_len_std == 0.0
    assert m.cv_burstiness == 0.0
    assert m.short_sentence_ratio == 1.0
    assert m.long_sentence_ratio == 0.0


def test_alternating_short_and_long_sentences_yield_high_burstiness() -> None:
    short_s = "Stop now."
    long_s = " ".join(f"word{i}" for i in range(30)) + "."
    text = f"{short_s} {long_s} {short_s} {long_s}"
    m = analyze_text(text)
    assert m.sentence_count == 4
    assert m.min_sentence_len == 2
    assert m.max_sentence_len == 30
    assert m.sentence_len_std == 14.0
    assert m.cv_burstiness == pytest.approx(14.0 / 16.0, abs=1e-4)
    assert m.short_sentence_ratio == 0.5
    assert m.long_sentence_ratio == 0.5


def test_mattr_is_length_invariant_on_periodic_vocabulary() -> None:
    # A repeating 50-word unique cycle always has 50 unique words in every 50-word window.
    base_cycle = [f"tok{i}" for i in range(50)]
    short_seq = base_cycle * 2  # 100 words
    long_seq = base_cycle * 10  # 500 words
    assert compute_mattr(short_seq, window=50) == pytest.approx(1.0)
    assert compute_mattr(long_seq, window=50) == pytest.approx(1.0)


def test_mattr_handles_short_and_empty_inputs() -> None:
    assert compute_mattr([], window=50) == 0.0
    assert compute_mattr(["cat", "dog", "cat", "bird"], window=50) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        compute_mattr(["a", "b"], window=0)


def test_mattr_evicts_zero_counts_and_stays_bounded() -> None:
    # All-unique stream across 150 tokens must stay exactly 1.0 (never > 1.0 from ghost keys).
    all_unique = [f"uniq_{i}" for i in range(150)]
    score = compute_mattr(all_unique, window=10)
    assert score == pytest.approx(1.0)
    assert 0.0 <= score <= 1.0

    # Mixed repeating/unique stream must stay strictly bounded in [0.0, 1.0].
    mixed = ["alpha", "beta", "alpha", "gamma", "delta", "alpha"] * 20
    mixed_score = compute_mattr(mixed, window=5)
    assert 0.0 < mixed_score <= 1.0


def test_cliche_detection_matches_inflections_without_false_positives() -> None:
    text = (
        "Moreover, we are delving into a multifaceted tapestry. "
        "It is crucial to avoid unrelated words like shelve or delve-free."
    )
    hits = detect_cliches(text)
    assert hits["moreover"] == 1
    assert hits["delve"] == 2  # "delving" and "delve" inside hyphenated token
    assert hits["multifaceted"] == 1
    assert hits["tapestry"] == 1
    assert hits["it_is_crucial"] == 1
    assert "furthermore" not in hits


def test_triad_list_and_punctuation_rates() -> None:
    text = (
        "We value speed, clarity, and rigor; however, does precision matter? "
        "Note two markers: one--two and three\u2014four."
    )
    m = analyze_text(text)
    assert m.triad_list_count == 1
    assert m.punctuation.semicolon > 0
    assert m.punctuation.question_mark > 0
    assert m.punctuation.colon > 0
    assert m.punctuation.em_dash > 0
