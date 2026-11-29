# rlhf-mode-collapse-bench (`stylebench`)

Empirical stylometry harness and reproducible benchmark quantifying **RLHF stylometric mode collapse** in small language models (`Qwen/Qwen3-4B-Base` vs. `Qwen/Qwen3-4B`) across decoding physics, test-time fast weights (`In-Place-TTT`), and adapter/preference tuning (`QLoRA` + `DPO`).

* **License:** MIT
* **Current Milestone:** Modules 1 & 2 Complete (Pure-Python Stylometry Engine + Live `Qwen3-4B` GPU Entropy & Decoding Physics Benchmark)
* **Next Milestone:** Module 3 (`QLoRA` SFT + `DPO` vs. `ByteDance-Seed/In-Place-TTT` Weight-Level Adaptation)

---

## System Architecture

```mermaid
flowchart LR
    DATA["Paired Corpora (Pre-1928 Public Domain + Matched Prompts)"] --> PROBE["probe/ (Qwen3-4B-Base vs. Qwen3-4B, 4-bit NF4)"]
    PROBE --> TOK["tokenizer.py (Abbrev & Quote-Safe Split)"]
    TOK --> MET["metrics.py (Burstiness, O(N) MATTR-50, Cliches, Triads)"]
    MET --> CMP["benchmark.py (Cohen's d & Telemetry Tables)"]
    CMP --> REP["reports/ (Verified JSON & Markdown Artifacts)"]
```

---

## Verified Empirical Results: Module 2 (`Qwen3-4B` on NVIDIA L4, 4-bit NF4)

Full telemetry archived in [`reports/module2_qwen3_results.md`](reports/module2_qwen3_results.md) and [`reports/module2_qwen3_results.json`](reports/module2_qwen3_results.json).

### 1. Direct Proof of RLHF Entropy Collapse on Authentic Human Prose (`n=10`)
Evaluating 10 verbatim pre-1928 public-domain essays (Mark Twain, G.K. Chesterton, Ralph Waldo Emerson; Wikisource revision IDs logged in `data/public/human_public_domain.jsonl`):

| Model | Mean Cross-Entropy | Mean Perplexity | Next-Token Entropy (nats) | Mean Top-1 Prob |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-4B-Base` (pre-RLHF) | 3.0702 | **23.12** | **2.9646** | 0.4104 |
| `Qwen/Qwen3-4B` (post-RLHF) | 3.6693 | **40.76** (`+76.3%`) | **1.9790** (`-33.2%`) | 0.5570 (`+35.7%`) |

Post-training alignment stripped **33.2%** of next-token Shannon entropy, pushed top-1 confidence from `41.0%` to `55.7%`, and increased surprise (Perplexity) on human literature by **76.3%**.

### 2. Zero-Training Decoding Physics Shootout (`n=10` Matched Topics per Preset)
Every `Qwen/Qwen3-4B` run uses `enable_thinking=False` to disable hidden `<think>` reasoning blocks and isolate pure essay prose.

| Group / Preset | `cv_burstiness` | `cliche / 1k` | `triad / 1k` | `mattr_50` | `tok/s` | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `human_public_domain` (ref) | **0.547** | 0.31 | 3.61 | 0.774 | n/a | n/a |
| `base_raw` (`Qwen3-4B-Base`) | **0.541** | **0.00** | 2.35 | 0.785 | 12.0 | 2,615 |
| `instruct_default` (`T=0.7, top_p=0.9`) | **0.284** | 3.03 | 4.71 | 0.794 | 11.9 | 4,434 |
| `instruct_min_p` (`T=1.1, min_p=0.08`) | **0.279** | 2.58 | 7.80 | 0.812 | 11.8 | 4,429 |
| `instruct_logit_clamp` (`-3.0` on 58 tokens) | **0.281** | 2.67 | 4.65 | 0.823 | 11.8 | 4,428 |

### Key Empirical Findings (Including What Failed)
1. **Pre-RLHF Base Matches Human Cadence:** `Qwen3-4B-Base` naturally produced `0.541` sentence-length burstiness (nearly identical to `0.547` in Twain/Chesterton/Emerson) with `0.00` RLHF cliches.
2. **Decoding Physics Hit a Hard Wall at `cv_burstiness ~= 0.28` (Negative Result):** RLHF cut burstiness in half (`0.541` -> `0.284`, `-47.5%`). Neither high-temperature `Min-P` (`0.279`) nor subtracting `-3.0` logit bias across 58 cliche BPE tokens (`0.281`) recovered natural sentence-length variance. Inspecting raw completions confirmed both `instruct_default` and `instruct_logit_clamp` still opened with identical RLHF antithesis templates (*"isn't just about X ... it's about Y"*).
3. **`MATTR-50` "Thesaurus Spraying" Replicated on Live Weights:** Contrary to naive intuition that AI has lower vocabulary variety, local 50-word diversity rose monotonically under RLHF and sampling pressure (`0.774` Human -> `0.785` Base -> `0.794` Default -> `0.812` Min-P -> `0.823` Logit Clamp). Human essayists deliberately repeat concrete anchor nouns for rhythm; RLHF prose cycles abstract synonyms to avoid repetition.
4. **Scientific Implication for Module 3:** Because inference-time decoding levers only perturb token selection at the final `W_U` / Softmax layer while RLHF rhythm collapse is encoded deeper in the weights, breaking past the `0.28` burstiness ceiling requires weight-level interventions (`QLoRA + DPO` or `In-Place-TTT`).

---

## Engineering Tradeoffs & Decision Log

| Decision | Chosen Design | Naive Alternative Rejected | Why |
| :--- | :--- | :--- | :--- |
| **Lexical Richness** | Sliding-window `MATTR-50` in $O(N)$ via `Counter` | Naive `unique / total` TTR | Naive TTR artificially drops as essay length grows; `MATTR-50` stays length-invariant across 200-word and 2,000-word texts. |
| **Sentence Splitting** | Sentinel-protected regex with fixed-width lookbehinds | `text.split(".")` | Naive splitting shatters `Dr.`, `U.S.`, and `3.14` into fake fragments and eats closing quotes. |
| **BPE Logit Bias Guard** | Penalize all 4 case/leading-space variants with `min_alpha_chars >= 4` | Penalizing raw first subword token IDs | Prevents penalizing common short prefixes (e.g., `"in"` inside `"intricate"`) that would corrupt normal grammar. |
| **Dependency Split** | Zero runtime deps in core; `[ml]` extra for PyTorch/HF/bitsandbytes | Bundling PyTorch in base install | Local CPU unit tests (`24/24`) install and run in ~1 second; cloud GPU runners install `[ml]` cleanly. |
| **Copyright & Privacy Firewall** | Pre-1928 US public-domain prose committed; `data/private/` & `data/external/` gitignored + tested | Committing copyrighted essays or personal drafts | Keeps the MIT repo legally clean while enabling local offline voice testing via `tests/test_firewall.py`. |

---

## 10-Second Reproducible Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dev environment (pure Python, ~1 second)
uv sync --dev

# 2. Run linter and full CPU test suite (24 tests, including privacy firewall & entropy math)
uv run ruff check .
uv run pytest -v

# 3. Reproduce the Module 1 stylometry comparison table
uv run stylebench compare \
  --human data/public/human_public_domain.jsonl \
  --ai data/public/ai_rlhf_baseline.jsonl

# 4. Inspect any local text file
uv run stylebench inspect path/to/essay.txt
```

To reproduce the live `Qwen3-4B` GPU benchmarks on Google Colab (`L4`/`T4`) or Kaggle (`T4 x2`), open [`notebooks/module2_qwen3_probe.ipynb`](notebooks/module2_qwen3_probe.ipynb).

---

## Benchmark Roadmap

| Module | Scope | Status |
| :--- | :--- | :--- |
| **Module 1** | Pure-Python stylometry engine (`burstiness`, `MATTR-50`, cliches, triads, punctuation, Cohen's $d$), CLI, privacy firewall, CI | **Complete** |
| **Module 2** | `Qwen/Qwen3-4B-Base` vs. `Qwen/Qwen3-4B` (`enable_thinking=False`) Perplexity, Entropy, and zero-training decoding (`Temperature`, `Min-P`, `Logit Bias`) | **Complete (Verified on NVIDIA L4)** |
| **Module 3** | Memory Ladder shootout: Context Prompting vs. First-Principles `In-Place-TTT` (`mlp.down_proj`) vs. `QLoRA` + On-Policy `DPO` (IQ guard, VRAM, `tok/s`) | **Code Ready (Run on Colab Pro L4)** |
| **Module 4** | Final `v0.1.0` public MIT release, full failure analysis, and interactive next-token slider widget telemetry for `prasiddha.dev` | Queued |
