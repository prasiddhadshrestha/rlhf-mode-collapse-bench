"""Deterministic within-essay vs. corpus-level homogenization & pass@k harness (v0.4.0).

Designed to answer the open question from v0.3.1 Related Work:
why local within-essay vocabulary diversity (MATTR-50) can remain flat or rise after
post-training while corpus-level diversity across N=20 generations collapses.

All corpus metrics enforce three anti-confound invariants:
1. Common-span truncation (default 160 words, strictly below all-MiniLM-L6-v2's
   256 WordPiece limit) so Distinct-n, Self-BLEU-4, and cosine similarity see
   identical text spans across arms regardless of stopping length.
2. Deterministic degenerate-sample detection (empty/short outputs and n-gram loops)
   reported alongside diversity metrics so untemplated base loops cannot masquerade
   as genuine diversity.
3. Optional GSM8K final-answer line stripping (trailing ``#### <num>``) so GRPO
   format rewards do not artificially inflate reasoning-body similarity.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from stylebench.metrics import analyze_text
from stylebench.tokenizer import tokenize_words_lower

# WHY: all-MiniLM-L6-v2 truncates inputs at 256 WordPiece tokens (~180-200 English words).
# Capping at 160 whitespace words keeps every sample below the embedding cutoff while
# holding text length constant for length-sensitive Distinct-n and Self-BLEU-4.
DEFAULT_EVAL_WORD_CAP = 160
DEFAULT_EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

_GSM8K_ANSWER_LINE_RE = re.compile(
    r"(?:\n|\r\n|\s)*####\s*[^\n\r]*\s*$",
    flags=re.IGNORECASE,
)


def strip_gsm8k_answer_line(text: str) -> str:
    """Strip the trailing GSM8K ``#### <num>`` format line from a reasoning trace.

    WHY: GRPO format rewards force every sample to end with ``#### <num>``. Stripping
    that shared suffix isolates homogenization in the reasoning body itself.
    """
    return _GSM8K_ANSWER_LINE_RE.sub("", text).strip()


def truncate_to_word_cap(
    text: str,
    word_cap: int = DEFAULT_EVAL_WORD_CAP,
) -> tuple[str, int, bool]:
    """Truncate text to at most ``word_cap`` whitespace-delimited words.

    Returns ``(truncated_text, raw_word_count, was_truncated)``.
    """
    if word_cap <= 0:
        raise ValueError("word_cap must be a positive integer")
    tokens = text.split()
    raw_count = len(tokens)
    if raw_count <= word_cap:
        return " ".join(tokens), raw_count, False
    return " ".join(tokens[:word_cap]), raw_count, True


def detect_degenerate_sample(
    text: str,
    *,
    min_words: int = 15,
    ngram_n: int = 5,
    max_ngram_repeats: int = 4,
    min_distinct_4: float = 0.35,
) -> tuple[bool, list[str]]:
    """Deterministically flag empty, ultra-short, or n-gram looping generations.

    WHY: Untemplated base models at temperature=0.8 can loop or drift into gibberish,
    which artificially inflates naive corpus diversity if left unmeasured.
    """
    words = tokenize_words_lower(text)
    reasons: list[str] = []

    if len(words) < min_words:
        reasons.append("empty_or_too_short")
        return True, reasons

    if len(words) >= ngram_n:
        ngrams = [tuple(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)]
        most_common_count = Counter(ngrams).most_common(1)[0][1]
        if most_common_count >= max_ngram_repeats:
            reasons.append(f"repeated_{ngram_n}gram_loop")

    if len(words) >= 40:
        four_grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        distinct_4 = len(set(four_grams)) / len(four_grams)
        if distinct_4 < min_distinct_4:
            reasons.append("low_distinct_4_loop")

    return bool(reasons), reasons


def compute_distinct_n(texts: Sequence[str], n: int) -> float:
    """Compute pooled corpus Distinct-n (unique n-grams / total n-grams)."""
    if n <= 0:
        raise ValueError("n must be a positive integer")
    total = 0
    unique: set[tuple[str, ...]] = set()
    for text in texts:
        words = tokenize_words_lower(text)
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            unique.add(tuple(words[i : i + n]))
            total += 1
    if total == 0:
        return 0.0
    return len(unique) / total


def compute_opening_bigram_entropy(texts: Sequence[str]) -> float:
    """Compute Shannon entropy (in nats) of opening 2-word bigrams across samples."""
    bigrams: list[tuple[str, str]] = []
    for text in texts:
        words = tokenize_words_lower(text)
        if len(words) >= 2:
            bigrams.append((words[0], words[1]))
    total = len(bigrams)
    if total == 0:
        return 0.0
    counts = Counter(bigrams)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(p)
    return entropy


def _ngrams_counter(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_sentence_bleu_4(
    hypothesis: Sequence[str],
    reference: Sequence[str],
) -> float:
    """Compute smoothed BLEU-4 between two token sequences (Chen & Cherry method 1).

    Uses add-1 smoothing for n >= 2 so sparse 4-gram overlap does not collapse to 0.0.
    """
    hyp_len = len(hypothesis)
    ref_len = len(reference)
    if hyp_len == 0 or ref_len == 0:
        return 0.0

    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / hyp_len))

    log_prec_sum = 0.0
    for n in range(1, 5):
        hyp_ng = _ngrams_counter(hypothesis, n)
        ref_ng = _ngrams_counter(reference, n)
        total = sum(hyp_ng.values())
        overlap = sum(min(count, ref_ng[gram]) for gram, count in hyp_ng.items())

        if n == 1:
            if total == 0 or overlap == 0:
                return 0.0
            prec = overlap / total
        else:
            # WHY: Add-1 smoothing on higher-order n-grams prevents zero-collapse on
            # 160-word prose pairs while preserving monotonic ordering of overlap.
            prec = (overlap + 1.0) / (total + 1.0)
        log_prec_sum += 0.25 * math.log(prec)

    return bp * math.exp(log_prec_sum)


def compute_self_bleu_4(texts: Sequence[str]) -> float:
    """Compute mean pairwise smoothed BLEU-4 across all ordered pairs (i != j)."""
    tokenized = [tokenize_words_lower(t) for t in texts]
    n = len(tokenized)
    if n < 2:
        return 0.0
    total_score = 0.0
    pair_count = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            total_score += compute_sentence_bleu_4(tokenized[i], tokenized[j])
            pair_count += 1
    return total_score / pair_count if pair_count > 0 else 0.0


def compute_mean_pairwise_cosine(embeddings: Sequence[Sequence[float]]) -> float:
    """Compute mean cosine similarity over all C(N, 2) unordered pairs (i < j)."""
    n = len(embeddings)
    if n < 2:
        return 0.0

    norms = [math.sqrt(sum(x * x for x in vec)) for vec in embeddings]
    total = 0.0
    pairs = 0
    for i in range(n):
        norm_i = norms[i]
        for j in range(i + 1, n):
            norm_j = norms[j]
            if norm_i == 0.0 or norm_j == 0.0:
                cos = 0.0
            else:
                dot = sum(a * b for a, b in zip(embeddings[i], embeddings[j], strict=True))
                cos = dot / (norm_i * norm_j)
            total += cos
            pairs += 1
    return total / pairs if pairs > 0 else 0.0


def embed_texts_sentence_transformer(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_EMBED_MODEL_ID,
    revision: str | None = None,
    device: str | None = None,
) -> list[list[float]]:
    """Encode texts using a frozen SentenceTransformer model (lazy import)."""
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if device is not None:
        kwargs["device"] = device

    model = SentenceTransformer(model_id, **kwargs)
    matrix = model.encode(
        list(texts),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [[float(v) for v in row] for row in matrix]


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive integers")
    if c < 0 or c > n:
        raise ValueError(f"c ({c}) must be in [0, n] where n={n}")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n})")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def summarize_pass_at_k(
    correct_counts: Sequence[int],
    n_samples: int,
    ks: Sequence[int] = (1, 4, 8, 16, 20),
) -> dict[str, float]:
    """Compute mean unbiased pass@k across prompts for every k <= n_samples."""
    if not correct_counts:
        return {f"pass@{k}": 0.0 for k in ks if k <= n_samples}
    out: dict[str, float] = {}
    for k in ks:
        if k > n_samples:
            continue
        vals = [estimate_pass_at_k(n_samples, c, k) for c in correct_counts]
        out[f"pass@{k}"] = round(statistics.fmean(vals), 4)
    return out


@dataclass(frozen=True)
class PromptHomogenizationReport:
    """Local-vs-corpus homogenization summary for one prompt across N samples."""

    prompt_id: str
    n_samples: int
    eval_word_cap: int
    raw_word_count_mean: float
    eval_word_count_mean: float
    truncated_fraction: float
    degenerate_count: int
    degenerate_rate: float
    # Local within-sample metrics (computed on the exact eval_word_cap span)
    local_mattr_50_mean: float
    local_cv_burstiness_mean: float
    local_cliche_per_1k_mean: float
    # Corpus-level diversity metrics across all N samples
    corpus_pairwise_cosine_mean: float | None
    corpus_self_bleu_4: float
    corpus_distinct_2: float
    corpus_distinct_3: float
    corpus_opening_bigram_entropy: float
    # Corpus-level metrics restricted to non-degenerate samples (guards against base loops)
    clean_n_samples: int
    clean_pairwise_cosine_mean: float | None
    clean_self_bleu_4: float | None
    clean_distinct_2: float | None
    clean_distinct_3: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_prompt_samples(
    prompt_id: str,
    raw_samples: Sequence[str],
    *,
    embeddings: Sequence[Sequence[float]] | None = None,
    eval_word_cap: int = DEFAULT_EVAL_WORD_CAP,
    strip_gsm8k_answer: bool = False,
) -> PromptHomogenizationReport:
    """Compute matched local and corpus homogenization metrics for one prompt's N samples."""
    n = len(raw_samples)
    if n == 0:
        raise ValueError("raw_samples must be non-empty")
    if embeddings is not None and len(embeddings) != n:
        raise ValueError(f"embeddings length ({len(embeddings)}) != raw_samples length ({n})")

    processed_texts: list[str] = []
    raw_word_counts: list[int] = []
    eval_word_counts: list[int] = []
    truncated_flags: list[bool] = []
    degenerate_flags: list[bool] = []

    for sample in raw_samples:
        cleaned = strip_gsm8k_answer_line(sample) if strip_gsm8k_answer else sample
        trunc_text, raw_wc, was_trunc = truncate_to_word_cap(cleaned, word_cap=eval_word_cap)
        is_deg, _ = detect_degenerate_sample(trunc_text)

        processed_texts.append(trunc_text)
        raw_word_counts.append(raw_wc)
        eval_word_counts.append(len(trunc_text.split()))
        truncated_flags.append(was_trunc)
        degenerate_flags.append(is_deg)

    local_docs = [analyze_text(t, doc_id=f"{prompt_id}_{i}") for i, t in enumerate(processed_texts)]
    local_mattr = statistics.fmean(d.mattr_50 for d in local_docs)
    local_burst = statistics.fmean(d.cv_burstiness for d in local_docs)
    local_cliche = statistics.fmean(d.cliche_per_1k_words for d in local_docs)

    all_cos = round(compute_mean_pairwise_cosine(embeddings), 4) if embeddings is not None else None
    all_self_bleu = round(compute_self_bleu_4(processed_texts), 4)
    all_d2 = round(compute_distinct_n(processed_texts, 2), 4)
    all_d3 = round(compute_distinct_n(processed_texts, 3), 4)
    all_open_ent = round(compute_opening_bigram_entropy(processed_texts), 4)

    clean_indices = [i for i, is_deg in enumerate(degenerate_flags) if not is_deg]
    clean_texts = [processed_texts[i] for i in clean_indices]
    clean_n = len(clean_texts)

    if clean_n >= 2:
        clean_cos = (
            round(compute_mean_pairwise_cosine([embeddings[i] for i in clean_indices]), 4)
            if embeddings is not None
            else None
        )
        clean_self_bleu: float | None = round(compute_self_bleu_4(clean_texts), 4)
        clean_d2: float | None = round(compute_distinct_n(clean_texts, 2), 4)
        clean_d3: float | None = round(compute_distinct_n(clean_texts, 3), 4)
    else:
        clean_cos = None
        clean_self_bleu = None
        clean_d2 = None
        clean_d3 = None

    deg_count = sum(1 for flag in degenerate_flags if flag)

    return PromptHomogenizationReport(
        prompt_id=prompt_id,
        n_samples=n,
        eval_word_cap=eval_word_cap,
        raw_word_count_mean=round(statistics.fmean(raw_word_counts), 2),
        eval_word_count_mean=round(statistics.fmean(eval_word_counts), 2),
        truncated_fraction=round(sum(1 for f in truncated_flags if f) / n, 4),
        degenerate_count=deg_count,
        degenerate_rate=round(deg_count / n, 4),
        local_mattr_50_mean=round(local_mattr, 4),
        local_cv_burstiness_mean=round(local_burst, 4),
        local_cliche_per_1k_mean=round(local_cliche, 3),
        corpus_pairwise_cosine_mean=all_cos,
        corpus_self_bleu_4=all_self_bleu,
        corpus_distinct_2=all_d2,
        corpus_distinct_3=all_d3,
        corpus_opening_bigram_entropy=all_open_ent,
        clean_n_samples=clean_n,
        clean_pairwise_cosine_mean=clean_cos,
        clean_self_bleu_4=clean_self_bleu,
        clean_distinct_2=clean_d2,
        clean_distinct_3=clean_d3,
    )


def _mean_and_range(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {
        "mean": round(statistics.fmean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "n": len(values),
    }


def aggregate_arm_homogenization(
    arm_id: str,
    prompt_reports: Sequence[PromptHomogenizationReport],
) -> dict[str, Any]:
    """Aggregate prompt-level homogenization reports across an arm with exact [min, max]."""
    if not prompt_reports:
        raise ValueError("prompt_reports must be non-empty")

    cos_vals = [
        r.corpus_pairwise_cosine_mean
        for r in prompt_reports
        if r.corpus_pairwise_cosine_mean is not None
    ]
    clean_cos_vals = [
        r.clean_pairwise_cosine_mean
        for r in prompt_reports
        if r.clean_pairwise_cosine_mean is not None
    ]
    clean_bleu_vals = [
        r.clean_self_bleu_4 for r in prompt_reports if r.clean_self_bleu_4 is not None
    ]
    clean_d2_vals = [r.clean_distinct_2 for r in prompt_reports if r.clean_distinct_2 is not None]
    clean_d3_vals = [r.clean_distinct_3 for r in prompt_reports if r.clean_distinct_3 is not None]

    return {
        "arm_id": arm_id,
        "n_prompts": len(prompt_reports),
        "n_samples_per_prompt": prompt_reports[0].n_samples,
        "eval_word_cap": prompt_reports[0].eval_word_cap,
        "raw_word_count_mean": _mean_and_range([r.raw_word_count_mean for r in prompt_reports]),
        "eval_word_count_mean": _mean_and_range([r.eval_word_count_mean for r in prompt_reports]),
        "truncated_fraction": _mean_and_range([r.truncated_fraction for r in prompt_reports]),
        "degenerate_rate": _mean_and_range([r.degenerate_rate for r in prompt_reports]),
        "local_mattr_50": _mean_and_range([r.local_mattr_50_mean for r in prompt_reports]),
        "local_cv_burstiness": _mean_and_range(
            [r.local_cv_burstiness_mean for r in prompt_reports]
        ),
        "local_cliche_per_1k": _mean_and_range(
            [r.local_cliche_per_1k_mean for r in prompt_reports]
        ),
        "corpus_pairwise_cosine": _mean_and_range(cos_vals),
        "corpus_self_bleu_4": _mean_and_range([r.corpus_self_bleu_4 for r in prompt_reports]),
        "corpus_distinct_2": _mean_and_range([r.corpus_distinct_2 for r in prompt_reports]),
        "corpus_distinct_3": _mean_and_range([r.corpus_distinct_3 for r in prompt_reports]),
        "corpus_opening_bigram_entropy": _mean_and_range(
            [r.corpus_opening_bigram_entropy for r in prompt_reports]
        ),
        "clean_pairwise_cosine": _mean_and_range(clean_cos_vals),
        "clean_self_bleu_4": _mean_and_range(clean_bleu_vals),
        "clean_distinct_2": _mean_and_range(clean_d2_vals),
        "clean_distinct_3": _mean_and_range(clean_d3_vals),
    }
