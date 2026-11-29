# rlhf-mode-collapse-bench (`stylebench`)

Empirical stylometry harness and reproducible benchmark quantifying **RLHF stylometric mode collapse** in small language models (`Qwen3-4B`) across decoding physics, test-time fast weights (`In-Place-TTT`), and adapter/preference tuning (`QLoRA` + `DPO`).

* **License:** MIT
* **Current Milestone:** Module 1 Complete (Pure-Python Deterministic Stylometry Engine & Paired Baseline Corpus)
* **Next Milestone:** Module 2 (`Qwen3-4B-Base` vs. `Qwen3-4B-Instruct` Logits, Perplexity, & Decoding Physics)

---

## System Architecture

```mermaid
flowchart LR
    DATA["Paired JSONL Corpora (Public Domain vs. RLHF)"] --> TOK["tokenizer.py (Abbrev & Decimal Safe)"]
    TOK --> MET["metrics.py (Burstiness, O(N) MATTR-50, Cliches, Triads)"]
    MET --> CMP["benchmark.py (Group Aggregator & Cohen's d)"]
    CMP --> CLI["cli.py (Markdown & JSON Telemetry)"]
    CMP --> M2["Module 2-3 Hook: extra{} (Perplexity, Entropy, KL)"]
```

---

## Engineering Tradeoffs & Decision Log

| Decision | Chosen Design | Naive Alternative Rejected | Why |
| :--- | :--- | :--- | :--- |
| **Lexical Richness** | Sliding-window `MATTR-50` in $O(N)$ using `Counter` | Naive `unique / total` Type-Token Ratio (TTR) | Naive TTR artificially drops as essay length grows; `MATTR-50` stays length-invariant across 200-word and 2,000-word texts. |
| **Sentence Splitting** | Sentinel-protected regex (`Dr.`, `U.S.`, `3.14`, `...`, quotes) | `text.split(".")` | Naive splitting shatters abbreviations and decimals into fake 1-word sentences, corrupting burstiness (`sentence_len_std`). |
| **Effect Size** | Standardized **Cohen's $d$** (`AI - Human` over pooled SD) | Raw mean difference alone | Raw deltas cannot be compared across units (words vs. ratios vs. rates per 1k words); Cohen's $d$ ranks which signals separate prose most cleanly. |
| **Dependency Split** | Zero runtime deps in core; `[ml]` extra for PyTorch/HF | Bundling PyTorch in base install | Module 1 installs and tests in ~1 second on any CPU laptop; cloud GPU runs install `uv sync --extra ml` cleanly. |
| **Copyright & Privacy Firewall** | Pre-1928 US public-domain prose committed; `data/private/` & `data/external/` gitignored + tested | Committing copyrighted essays or personal drafts | Keeps the MIT repo 100% legally clean while allowing offline evaluation of private writing samples via `tests/test_firewall.py`. |

---

## Verified Module 1 Baseline (`n=10` Matched Topics)

Human corpus: 10 verbatim pre-1928 public-domain essays fetched from Wikisource with revision IDs recorded in `data/public/human_public_domain.jsonl` (Mark Twain, G.K. Chesterton, Ralph Waldo Emerson).  
Control corpus: 10 topic-matched standard RLHF-style control essays in `data/public/ai_rlhf_baseline.jsonl` (`ai_rlhf_control_v1`).

| Metric | Human Mean (+/- SD) | AI Control Mean (+/- SD) | Delta (AI - Human) | Cohen's d |
| :--- | ---: | ---: | ---: | ---: |
| `mean_sentence_len` | 23.260 (+/- 5.623) | 17.389 (+/- 0.600) | -5.871 | -1.468 |
| `sentence_len_std` | 12.598 (+/- 3.585) | 2.482 (+/- 0.541) | -10.117 | -3.946 |
| `cv_burstiness` | 0.547 (+/- 0.110) | 0.143 (+/- 0.032) | -0.404 | -4.999 |
| `short_sentence_ratio` | 0.096 (+/- 0.113) | 0.000 (+/- 0.000) | -0.096 | -1.210 |
| `long_sentence_ratio` | 0.354 (+/- 0.140) | 0.000 (+/- 0.000) | -0.354 | -3.570 |
| `mattr_50` | 0.774 (+/- 0.026) | 0.939 (+/- 0.016) | +0.165 | +7.554 |
| `cliche_per_1k_words` | 0.310 (+/- 0.979) | 49.239 (+/- 3.297) | +48.929 | +20.117 |
| `triad_per_1k_words` | 3.613 (+/- 2.645) | 23.879 (+/- 5.075) | +20.266 | +5.008 |
| `punct.em_dash_per_1k` | 3.491 (+/- 4.977) | 0.000 (+/- 0.000) | -3.491 | -0.992 |
| `punct.semicolon_per_1k` | 9.947 (+/- 7.922) | 1.039 (+/- 2.191) | -8.908 | -1.533 |
| `punct.question_per_1k` | 2.140 (+/- 5.128) | 0.000 (+/- 0.000) | -2.140 | -0.590 |
| `punct.comma_per_1k` | 72.596 (+/- 22.938) | 95.462 (+/- 13.965) | +22.867 | +1.204 |

### Key Empirical Observations
1. **Cadence Collapse (`cv_burstiness`):** Human essayists swing heavily between short punchy lines and sprawling thoughts (`0.547`), whereas RLHF-style prose flattens into a rigid 16 to 19 word metronome (`0.143`, `-73.9%`, Cohen's $d = -4.999$).
2. **The `MATTR-50` Inversion ("Thesaurus Spraying"):** Naive intuition predicts AI text has *lower* vocabulary variety. Our benchmark showed the opposite (`0.939` AI vs. `0.774` Human, $d = +7.554$): strong human writers deliberately repeat concrete anchor nouns for rhythmic clarity, while RLHF prose avoids repeating words inside a 50-word window by cycling abstract synonyms (*insight, perspective, framework, landscape*).

### Current Limitations (Honest Scope)
* **Control Corpus Provenance:** `ai_rlhf_baseline.jsonl` (`ai_rlhf_control_v1`) is a 10-topic Module 1 harness validation baseline, not yet live `Qwen3-4B` GPU generations. Module 2 will replace and expand this to `n >= 50` live `Qwen3-4B-Base` vs. `Qwen3-4B-Instruct` completions with token-level Cross-Entropy Loss and Perplexity.
* **Historical Prose Skew:** Pre-1928 essayists naturally use longer sentences and more semicolons than 2026 technical writers. Module 2 adds modern external corpora (via gitignored fetch scripts in `data/external/`) alongside local private comparisons.

---

## 10-Second Reproducible Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dev environment (pure Python, ~1 second)
uv sync --dev

# 2. Run linter and full test suite (including privacy firewall checks)
uv run ruff check .
uv run pytest -v

# 3. Reproduce the Module 1 Human-vs-AI benchmark table
uv run stylebench compare \
  --human data/public/human_public_domain.jsonl \
  --ai data/public/ai_rlhf_baseline.jsonl

# 4. Inspect any local text file
uv run stylebench inspect path/to/essay.txt
```

---

## Benchmark Roadmap

| Module | Scope | Status |
| :--- | :--- | :--- |
| **Module 1** | Pure-Python stylometry engine (`burstiness`, `MATTR-50`, cliches, triads, punctuation, Cohen's $d$), CLI, privacy firewall, CI | **Complete** |
| **Module 2** | `Qwen/Qwen3-4B-Base` vs. `Qwen/Qwen3-4B` (`enable_thinking=False`) Perplexity, Entropy, and zero-training decoding (`Temperature`, `Min-P`, `Logit Bias`) | **Code Ready (Run on Free T4 GPU)** |
| **Module 3** | Memory Ladder shootout: Context Prompting vs. `ByteDance-Seed/In-Place-TTT` vs. `QLoRA` SFT + `DPO` (with KL leash, VRAM, `tok/s`, dollar cost) | Queued |
| **Module 4** | Final v0.1.0 MIT release, full failure analysis, and JSON export for interactive next-token slider visualization | Queued |
