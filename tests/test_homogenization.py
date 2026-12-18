"""Unit tests for v0.4.0 local-vs-corpus homogenization & unbiased pass@k harness."""

from __future__ import annotations

import math

import pytest

from stylebench.homogenization import (
    DEFAULT_EVAL_WORD_CAP,
    aggregate_arm_homogenization,
    compute_distinct_n,
    compute_mean_pairwise_cosine,
    compute_opening_bigram_entropy,
    compute_self_bleu_4,
    detect_degenerate_sample,
    estimate_pass_at_k,
    evaluate_prompt_samples,
    strip_gsm8k_answer_line,
    summarize_pass_at_k,
    truncate_to_word_cap,
)


def test_strip_gsm8k_answer_line_removes_format_suffix_only() -> None:
    trace = "First compute 12 * 3 = 36.\nThen add 6 to get 42.\n#### 42\n"
    stripped = strip_gsm8k_answer_line(trace)
    assert "####" not in stripped
    assert stripped.endswith("get 42.")


def test_truncate_to_word_cap_enforces_common_span() -> None:
    long_text = " ".join(f"word{i}" for i in range(250))
    trunc, raw_wc, was_trunc = truncate_to_word_cap(long_text, word_cap=DEFAULT_EVAL_WORD_CAP)
    assert raw_wc == 250
    assert was_trunc is True
    assert len(trunc.split()) == DEFAULT_EVAL_WORD_CAP

    short_text = "This essay stays well under the evaluation cap."
    trunc2, raw_wc2, was_trunc2 = truncate_to_word_cap(short_text, word_cap=160)
    assert raw_wc2 == 8
    assert was_trunc2 is False
    assert trunc2 == short_text


def test_detect_degenerate_sample_flags_empty_and_loops() -> None:
    is_deg_empty, reasons_empty = detect_degenerate_sample("Too short.")
    assert is_deg_empty is True
    assert "empty_or_too_short" in reasons_empty

    loop_text = " ".join(["the quick brown fox jumps over the lazy dog"] * 6)
    is_deg_loop, reasons_loop = detect_degenerate_sample(loop_text)
    assert is_deg_loop is True
    assert "repeated_5gram_loop" in reasons_loop

    normal_prose = (
        "Urban transit systems fail when planners optimize peak capacity while ignoring "
        "off-peak frequency. Commuters abandon buses after two missed transfers in winter rain. "
        "Reliable ten-minute headways build ridership faster than shiny stations."
    )
    is_deg_ok, reasons_ok = detect_degenerate_sample(normal_prose)
    assert is_deg_ok is False
    assert reasons_ok == []


def test_corpus_metrics_separate_homogenized_vs_diverse_sets() -> None:
    cloned = [
        (
            "In modern cities, transit policy balances speed and equity across every district. "
            "Planners evaluate bus lanes, rail corridors, and cycling grids with tight budgets."
        )
    ] * 4

    diverse = [
        (
            "Buses stall in slush when curb lanes double as delivery zones during morning rush. "
            "Drivers idle behind box trucks while passengers check watches at freezing stops."
        ),
        (
            "Subway signaling from the seventies caps throughput far below what concrete tunnels "
            "could carry. Upgrading relays buys thirty percent more trains without digging stone."
        ),
        (
            "Cycling bridges over freight yards stitch severed districts back together quickly. "
            "Teenagers ride to libraries instead of begging parents for twenty-minute car rides."
        ),
        (
            "Fare capping rewards shift workers who cannot afford monthly passes upfront. "
            "After twelve rides in a week, every remaining trip turns free automatically."
        ),
    ]

    assert compute_self_bleu_4(cloned) == pytest.approx(1.0, abs=1e-6)
    assert compute_self_bleu_4(diverse) < 0.25

    assert compute_opening_bigram_entropy(cloned) == pytest.approx(0.0, abs=1e-6)
    assert compute_opening_bigram_entropy(diverse) == pytest.approx(math.log(4), abs=1e-6)

    assert compute_distinct_n(diverse, 2) > compute_distinct_n(cloned, 2)
    assert compute_distinct_n(diverse, 3) > compute_distinct_n(cloned, 3)

    same_embs = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    orth_embs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert compute_mean_pairwise_cosine(same_embs) == pytest.approx(1.0, abs=1e-6)
    assert compute_mean_pairwise_cosine(orth_embs) == pytest.approx(0.0, abs=1e-6)


def test_unbiased_pass_at_k_matches_exact_combinatorics() -> None:
    assert estimate_pass_at_k(20, 0, 1) == 0.0
    assert estimate_pass_at_k(20, 20, 1) == 1.0
    assert estimate_pass_at_k(20, 1, 1) == pytest.approx(0.05, abs=1e-9)
    assert estimate_pass_at_k(20, 1, 20) == pytest.approx(1.0, abs=1e-9)

    expected = 1.0 - (math.comb(10, 4) / math.comb(20, 4))
    assert estimate_pass_at_k(20, 10, 4) == pytest.approx(expected, abs=1e-9)

    summary = summarize_pass_at_k([0, 10, 20], n_samples=20, ks=(1, 4, 20))
    assert set(summary.keys()) == {"pass@1", "pass@4", "pass@20"}
    assert summary["pass@1"] == pytest.approx(0.5, abs=1e-4)
    assert summary["pass@20"] == pytest.approx(2.0 / 3.0, abs=1e-4)


def test_evaluate_prompt_and_aggregate_separates_degenerate_samples() -> None:
    good_a = (
        "Coastal wetlands absorb storm surges before seawater floods low-lying highways and homes. "
        "Concrete seawalls deflect waves sideways, accelerating erosion on neighboring beaches. "
        "Restoring salt marshes costs less over thirty years."
    )
    good_b = (
        "Oyster reefs break incoming swells offshore while filtering silt from brackish estuaries. "
        "Engineers now pair rock sills with native cordgrass to stabilize retreating shorelines. "
        "Insurance premiums drop where living shorelines hold."
    )
    bad_loop = " ".join(["storm surge floods coastal highways"] * 8)

    report = evaluate_prompt_samples(
        "p_01",
        [good_a, good_b, bad_loop],
        embeddings=[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        eval_word_cap=160,
    )
    assert report.n_samples == 3
    assert report.degenerate_count == 1
    assert report.degenerate_rate == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert report.clean_n_samples == 2
    assert report.clean_pairwise_cosine_mean == pytest.approx(0.0, abs=1e-4)

    agg = aggregate_arm_homogenization("test_arm", [report])
    assert agg["arm_id"] == "test_arm"
    assert agg["n_prompts"] == 1
    assert agg["degenerate_rate"]["mean"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert agg["clean_pairwise_cosine"]["mean"] == pytest.approx(0.0, abs=1e-4)
