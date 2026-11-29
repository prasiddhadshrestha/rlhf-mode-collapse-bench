"""stylebench: Deterministic stylometry and RLHF mode collapse benchmark harness."""

from stylebench.benchmark import (
    compare_corpora,
    compute_cohens_d,
    format_markdown_report,
    load_jsonl,
)
from stylebench.metrics import (
    RLHF_CLICHE_PATTERNS,
    RLHF_LEXICON_VERSION,
    analyze_text,
    compute_mattr,
    detect_cliches,
)
from stylebench.schemas import (
    BenchmarkReport,
    ComparisonRow,
    DocumentMetrics,
    DocumentRecord,
    PunctuationProfile,
)
from stylebench.tokenizer import split_sentences, tokenize_words, tokenize_words_lower

__version__ = "0.1.0"

__all__ = [
    "BenchmarkReport",
    "ComparisonRow",
    "DocumentMetrics",
    "DocumentRecord",
    "PunctuationProfile",
    "RLHF_CLICHE_PATTERNS",
    "RLHF_LEXICON_VERSION",
    "__version__",
    "analyze_text",
    "compare_corpora",
    "compute_cohens_d",
    "compute_mattr",
    "detect_cliches",
    "format_markdown_report",
    "load_jsonl",
    "split_sentences",
    "tokenize_words",
    "tokenize_words_lower",
]
