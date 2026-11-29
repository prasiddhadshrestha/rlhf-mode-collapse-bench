"""Unit tests for edge-case-safe sentence and word tokenization."""

from stylebench.tokenizer import split_sentences, tokenize_words, tokenize_words_lower


def test_split_sentences_preserves_abbreviations_and_decimals() -> None:
    text = (
        "Dr. Smith visited the U.S. in Jan. 2026 to measure 3.14 seconds, e.g. at noon. "
        "Did Mr. H. Pitt notice? Yes!"
    )
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0].startswith("Dr. Smith visited the U.S.")
    assert "3.14 seconds" in sentences[0]
    assert sentences[1] == "Did Mr. H. Pitt notice?"
    assert sentences[2] == "Yes!"


def test_split_sentences_respects_paragraph_breaks() -> None:
    text = "Short punchy heading\n\nSecond paragraph starts here. And ends here."
    sentences = split_sentences(text)
    assert sentences == [
        "Short punchy heading",
        "Second paragraph starts here.",
        "And ends here.",
    ]


def test_split_sentences_handles_quotes_and_ellipses() -> None:
    text = 'He whispered, "Wait... is that true?" Then he walked away.'
    sentences = split_sentences(text)
    assert len(sentences) == 2
    assert sentences[0] == 'He whispered, "Wait... is that true?"'
    assert sentences[1] == "Then he walked away."


def test_split_sentences_empty_or_whitespace() -> None:
    assert split_sentences("") == []
    assert split_sentences("   \n\n  \t ") == []


def test_tokenize_words_preserves_contractions_and_hyphens() -> None:
    text = "Don't break fine-tuning or author's voice, 42 times!"
    assert tokenize_words(text) == [
        "Don't",
        "break",
        "fine-tuning",
        "or",
        "author's",
        "voice",
        "42",
        "times",
    ]
    assert tokenize_words_lower("Author\u2019s Choice") == ["author's", "choice"]
