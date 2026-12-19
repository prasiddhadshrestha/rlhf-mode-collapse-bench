# rlhf-mode-collapse-bench (`stylebench`)

> **Why does post-training make AI writing sound robotic, and can you restore natural human prose without tripping reasoning guardrails?**
> *"RLHF" here refers to the full post-training pipeline; for `Qwen3-4B` and `Qwen3-8B`, that is strong-to-weak distillation from RL-trained Qwen3 teachers (Qwen3 Technical Report, §4).*
> We test prompting (`KV`), test-time fast weights (`TTT`), and preference fine-tuning (`DPO`) across `Qwen3-4B`, `Qwen3-8B`, and `Mistral-7B`, then audit whether automated style scores actually match a blind human check.

**Reasoning Guardrail Definition (`Reasoning-50`):** **Reasoning-50** is our own deterministic guardrail: `10` hand-written arithmetic/logic questions plus `40` GSM8K-style word problems generated from `4` templates (`10` number variants each; JSON key `gsm8k_50`). It is not the official `openai/gsm8k` test set.

[![CI](https://github.com/prasiddhadshrestha/rlhf-mode-collapse-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/rlhf-mode-collapse-bench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

* **License:** MIT
* **Status:** `v0.4.1` (`v0.3.1` Stages 1-5 + `v0.4.0` Homogenization + `v0.4.1` Preregistered Format-Free GRPO vs. Coin-Flip Control: `PASS`; `60/60` automated tests, `0` ruff warnings, `0` mypy errors; telemetry archived in `reports/`)
* **Quick Links:** [Case Study (`prasi.dev`)](https://prasi.dev/notes/rlhf-goodhart-gap) | [2-Minute Plain-English Story](docs/pras/story.md) | [Failure Nodes (`FN-01` to `FN-08`)](docs/pras/failure-nodes.md) | [Plain-English Vocab](docs/pras/vocab.md) | [`v0.4.1` Preregistration](docs/PREREG_v041.md) | [`v0.3.0` Preregistered Roadmap](docs/V03_ROADMAP.md)

---

## Visual Summary (Generated Directly from `reports/` JSON Telemetry)

![The Burstiness Wall and Goodhart Split](docs/assets/burstiness_wall_goodhart_split.png)

![Style vs Reasoning Trade-Off Across Models](docs/assets/style_vs_reasoning_tradeoff.png)

![Phase 1 Within-Essay vs Cross-Sample Homogenization](docs/assets/v040_local_vs_corpus_homogenization.png)

![Phase 2 GRPO Format Learning vs Diversity Diagnostic](docs/assets/v040_grpo_format_vs_diversity.png)

![v0.4.1 Format-Free GRPO vs Coin-Flip Control](docs/assets/v041_grpo_math_vs_coinflip.png)

![v0.4.1 Format Drift and Opening-Phrase Concentration](docs/assets/v041_format_drift_and_openings.png)

---

## What Actually Surprised Me (30 Seconds)

1. **Sampling knobs (`Temperature`, `Min-P`, `Logit Bias`) hit a hard rhythm wall.** We expected strong logit penalties (`-3.0` on 58 cliché tokens) and `Min-P` to restore natural cadence. Instead, clichés barely moved (`3.03 -> 2.67` per 1k), burstiness stayed flat at `0.28`, and sampled outputs swapped in near-synonyms (consistent with Paech et al., Antislop, 2025, which shows surface phrase banning hits limits).
2. **Retraining weights (`In-Place-TTT` & `DPO-286`) either memorized the prompt or tripped our guardrails.** We expected scaled, regularized DPO (`286` pairs) to beat prompting cleanly. Instead, `8`-step TTT dropped clean reasoning (`8/8 -> 6/8`), and `DPO-286` crossed our preregistered `Reasoning-50` guardrail (`47 -> 44/50`, paired 95% CI `-16` to `+4` pts) on `Qwen3-4B`, dropped `MATTR-50` to `0.722` on `Qwen3-8B` (matching Paech et al., 2025 on DPO hurting lexical diversity), and dropped `Mistral-7B` from `28 -> 11/50`.
3. **Prompt steering cut AI clichés `75.6%` on `Qwen3-8B`, yet a single blind rater (the author) saw no Naturalness win (`11 vs. 11`, `50.0%`, `8` ties; initial blind pass `10 vs. 12`, `45.5%`).** We expected a `-75.6%` cliché drop and higher burstiness to feel clearly more natural to read; instead, automated counters celebrated a win that did not show up in blind human reading (an instance of Goodhart's Law on stylometric proxies).
4. **Local vocabulary richness (`MATTR-50`) and cross-sample diversity moved in opposite directions (`v0.4.0`, `Qwen3-4B`, `2,400` essays).** We expected a model with higher within-essay lexical variety to also write more varied essays across runs. Instead, chat-templated distilled `Qwen3-4B` instruct raised local `MATTR-50` (`0.7396 -> 0.8687`) while cross-sample sameness jumped (`clean cosine 0.7539 -> 0.9012`, `Self-BLEU-4 0.1078 -> 0.2176`, `opening-bigram entropy 2.57 -> 0.32 nats`). `KV` steering recovered some cross-sample diversity (`clean cosine 0.8510`, `Self-BLEU-4 0.1367`) but not opening diversity (`0.35` vs `0.32 nats`), while `58`-token logit clamping recovered none (`120/600` samples byte-identical to default).
5. **In a single `200`-step GRPO LoRA run (`Qwen3-1.7B-Base`, `seed=42`, `FN-07`), a `+21.2`-point jump in strict `pass@1` (`0.270 -> 0.482`) was almost entirely format compliance.** We expected strict `pass@1` gains to reflect either improved math reasoning or measurable diversity narrowing. Instead, `####` format compliance rose `35.0% -> 63.4%`, `pass@1 / format` stayed flat (`0.761-0.784`). Diversity is unsettled at this scale (`1,600` completions): GSM8K cosine stayed flat (`0.885 -> 0.886`), but GSM8K opening-bigram entropy fell at every checkpoint (`1.79 -> 1.65 nats`), and with one run and no per-prompt data archived we cannot test whether that drop is real.
6. **When format was removed from both reward and score (`v0.4.1`, preregistered `PASS`), GRPO beat a coin-flip control by `+11.5` pts on GSM8K-500 and `+14.2` pts on GSM-Symbolic, while collapsing answer openings.** Across 3 seeds (`Qwen3-1.7B-Base`, `25,600` completions/run, A100), real correctness reward raised lenient GSM8K-500 `+10.05` to `+10.57` pts and GSM-Symbolic `+9.97` to `+12.03` pts (all CIs above 0, above locked threshold `T = 3.00` pts). Meanwhile the `n=1` coin-flip control lost `-1.20` pts on GSM8K-500 and `-3.08` pts on GSM-Symbolic (`[-4.92, -1.20]`, CI excludes 0). Answer-opening diversity fell on real runs (`openH 1.40 -> 0.57-0.95 nats`) even as `starts_####` dropped to `<= 0.1%`, driven by opening-phrase concentration (`"let's break"` up to `67.6%`, `"to solve"` `38.1%`).

---

## The Intuition (30 Seconds)

Post-training an LLM to be polite and helpful makes it safer, but it also flattens its writing into repetitive corporate templates (*"delve"*, *"moreover"*, uniform sentence lengths). This project tests whether you can recover natural human prose **without crossing our `Reasoning-50` guardrail** across prompting (`KV`) and weight updates (`TTT`, `DPO`), and then checks whether automated style metrics actually match a blind human check.

---

## System Architecture

```mermaid
flowchart LR
    DATA["Disjoint Public-Domain Corpora (10 Held-Out + 20 Train)"] --> PROBE["probe/ (Qwen3-4B Base vs. Instruct & Decoding Physics)"]
    DATA --> TRAIN["train/ (Context KV, In-Place-TTT mlp.down_proj, QLoRA+DPO)"]
    PROBE --> RULER["stylebench Ruler (Burstiness, O(N) MATTR-50, Cliches, Cohen's d)"]
    TRAIN --> RULER
    TRAIN --> IQ["reasoning_eval.py (Math & Logic Forgetting Guard)"]
    RULER & IQ --> REP["reports/ (Verified JSON & Markdown Telemetry)"]
```

---

## Executive Summary of Empirical Findings

1. **Post-training narrowed `Qwen3-4B`'s next-token distribution (Module 2, NVIDIA L4):** On `10` public-domain essays, post-trained `Qwen3-4B` (distilled from RL-trained Qwen3 teachers) had **33.2%** lower next-token entropy than `Qwen3-4B-Base` (`2.9646 -> 1.9790 nats`), higher top-1 confidence (`41.0% -> 55.7%`), and **76.3%** higher mean per-essay perplexity on the human text (`23.12 -> 40.76`); the direction held on all `10` essays.
2. **Decoding Physics Hit a Hard Wall at `cv_burstiness ~= 0.28` (Module 2, NVIDIA L4):** `Qwen3-4B-Base` matched the human burstiness ratio (`0.541` vs. `0.547`, `0.00` clichés), though with shorter sentences (`15.9` vs. `23.3` words). Post-training cut burstiness in half (`0.284`), and neither high-temperature `Min-P` (`0.279`) nor `-3.0` Logit Bias across 58 cliché BPE tokens (`0.281`) recovered sentence-length variance.
3. **Few-Shot Context Prompting Beat Small-N Weight Updates on the Memory Ladder (Module 3, NVIDIA T4):** At small adaptation scale (`2` style references / `20` DPO pairs), `context_prompting_kv` was the only tier that moved burstiness past `0.28` in this `n = 10`, single-seed run (`0.273 -> 0.362`, `+32.6%`), cut clichés by **79.7%** (`3.84 -> 0.78 / 1k`), took `0s` adaptation, and kept `8/8` non-truncated reasoning accuracy.
4. **Honest Failure Modes Caught in Weight-Level Tiers:** Naive 8-step `In-Place-TTT` without meta-pretrained initialization memorized the 510-token chunk (`loss 3.74 -> 0.0855`, held-out PPL `36.94 -> 63.36`), while small-N (`n=20`) `QLoRA + On-Policy DPO` saturated in 2 steps (`0.693 -> 0.000`). Both weight-update tiers lost 2 of 8 clean reasoning questions (`8/8 -> 6/8`), though `QLoRA + DPO` was the only weight intervention that raised next-token entropy (`1.9714 -> 2.0961`).
5. **`v0.3.0` Preregistered Ablations & Blind Human Goodhart Finding (`Qwen3-8B`, `Mistral-7B`):** Scaling `DPO` (`50 -> 286` pairs) with combined entropy + cliché regularizers cut clichés by **46.7%** on `Qwen3-4B`, but crossed our preregistered `Reasoning-50` guardrail (`47 -> 44/50`; paired 95% CI `-16` to `+4` pts, `FN-04`), dropped `MATTR-50` from `0.863` to `0.722` (below the `0.774` human reference) on `Qwen3-8B`, and dropped `Mistral-7B` `Reasoning-50` from `28 -> 11/50` (CI `-50` to `-18` pts, `FN-05`). Meanwhile `kv_high_burstiness` scaled cleanly to `Qwen3-8B` on automated metrics (`-75.6%` clichés, `-1/50` `Reasoning-50`), yet in a **30-pair blind pairwise check by one rater (the author, `FN-06`)**, `kv_high_burstiness` did not beat baseline on Naturalness (`10 vs. 12` initial pass; `11 vs. 11`, `8` ties, Wilson 95% CI `[30.7%, 69.3%]` after a post-unblinding 1-pair correction on `plos_0019`), our preregistered primary endpoint. Flow (`13 vs. 8` initial `61.9%`; `13 vs. 7` post-correction `65.0%`, `p = 0.26`) and Specificity (`9 vs. 13`) were also not distinguishable from `50%` at this sample size. The automated gains did not show up as a human win; one rater and 30 pairs cannot say more than that.

### So What?
- **Automated style counters moved a lot (`-75.6%` clichés) while one blind rater saw no Naturalness gain (`50%`, CI `31%` to `69%`).** That gap is the warning, not a proof.
- **Prompting vs. weights:** Pushing model weights hard enough to shift style (`DPO-286`) repeatedly crossed the reasoning guardrail (`-3/50` on `Qwen3-4B`, `-17/50` on `Mistral-7B`) or dropped vocabulary diversity (`MATTR 0.722`), whereas in-context steering (`KV`) showed no clear `Reasoning-50` loss on `Qwen3-8B` (`-1/50`) while remaining cheap and reversible.
- **Who benefits:** Any ML engineer or eval builder deciding whether to trust automated proxy metrics vs. running a blind human sanity check before claiming a post-training or style fix works.

### Related Work
Post-training reducing output diversity and shifting style away from human writing is established (Kirk et al., ICLR 2024; Reinhart et al., PNAS 2025), and Antislop (Paech et al., 2025) shows that surface phrase banning hits limits while standard DPO can hurt lexical diversity. This repo is a small-scale replication on distilled `Qwen3` models; `v0.4.0` descriptively answers our `v0.3.1` open question by showing on `Qwen3-4B` (`30` prompts x `20` samples, `160`-word common span) that local within-essay `MATTR-50` rises (`0.7396 -> 0.8687`) at the same time cross-sample diversity falls (`clean cosine 0.7539 -> 0.9012`, `opening-bigram entropy 2.57 -> 0.32 nats`). Because `Qwen3-4B` instruct is distilled and chat-templated, this observational contrast does not isolate RL as the cause.

---

## Verified Benchmark Tables

All raw JSON telemetry and generated essays are archived in [`reports/`](reports/). Every `Qwen/Qwen3-4B` run sets `enable_thinking=False` to disable hidden `<think>` chains and isolate essay prose.

### Table 1: Post-Training Probability & Entropy Autopsy on Public-Domain Human Prose (`n=10`, NVIDIA L4)
Evaluated on 10 verbatim pre-1928 public-domain essays (Mark Twain, G.K. Chesterton, Ralph Waldo Emerson; Wikisource revision IDs logged in `data/public/human_public_domain.jsonl`). Both models score raw text with no chat template.

| Model | Mean Cross-Entropy | Mean of Per-Essay PPL | Next-Token Entropy (nats) | Mean Top-1 Prob |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-4B-Base` (base) | 3.0702 | **23.12** | **2.9646** | 0.4104 |
| `Qwen/Qwen3-4B` (post-trained) | 3.6693 | **40.76** (`+76.3%`) | **1.9790** (`-33.2%`) | 0.5570 (`+35.7%`) |

### Table 2: Zero-Training Decoding Physics Shootout (`n=10` Matched Topics, NVIDIA L4, 4-bit NF4)

| Group / Preset | `cv_burstiness` | `cliche / 1k` | `triad / 1k` | `mattr_50` | `tok/s` | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `human_public_domain` (ref) | **0.547** | 0.31 | 3.61 | 0.774 | n/a | n/a |
| `base_raw` (`Qwen3-4B-Base`) | **0.541** | **0.00** | 2.35 | 0.785 | 12.0 | 2,615 |
| `instruct_default` (`T=0.7, top_p=0.9`) | **0.284** | 3.03 | 4.71 | 0.794 | 11.9 | 4,434 |
| `instruct_min_p` (`T=1.1, min_p=0.08`) | **0.279** | 2.58 | 7.80 | 0.812 | 11.8 | 4,429 |
| `instruct_logit_clamp` (`-3.0` on 58 tokens) | **0.281** | 2.67 | 4.65 | 0.823 | 11.8 | 4,428 |

*Notable observation ("Thesaurus Spraying"):* `MATTR-50` is two-sided: too high reads as synonym-cycling, while too low reads as repetition. On pre-1928 essays, the human reference `MATTR-50` is `0.774`, while `base_raw` scored `0.785`, `instruct_default` scored `0.794`, and `instruct_logit_clamp` rose to `0.823` under sampling pressure. (We do not yet have a human `MATTR-50` reference on the PLOS prompt corpus.)

### Table 3: Memory Ladder Shootout on Held-Out Prompts (`n=10`, NVIDIA T4 High-RAM)
All 20 `train_human_disjoint.jsonl` training passages come from strictly disjoint pre-1928 works (verified by `tests/test_train.py`).

| Tier | `cv_burstiness` | `cliche/1k` | `mattr_50` | Held-Out PPL | Entropy | Reasoning (Clean /8, Raw /10) | Adapt (s) | `tok/s` | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `human_public_domain` (ref) | **0.547** | 0.31 | 0.774 | n/a | n/a | n/a | n/a | n/a | n/a |
| `instruct_baseline` | 0.273 | 3.84 | 0.797 | 36.94 | 1.9714 | **8/8** (`8/10`) | 0.0 | 14.2 | 9,693 |
| **`context_prompting_kv`** | **0.362** | **0.78** | **0.691** | 36.94 | 1.9714 | **8/8** (`8/10`) | **0.0** | 12.9 | 9,693 |
| `in_place_ttt_fast_weights` | 0.255 | 2.00 | 0.809 | 63.36 | 1.6016 | 6/8 (`6/10`) | 48.3 | 14.0 | 10,034 |
| `qlora_dpo_slow_weights` | 0.292 | 3.95 | 0.796 | 38.31 | **2.0961** | 6/8 (`6/10`) | 396.5 | 6.9 | 5,393 |

### Table 4: `v0.2.0` Pre-Nov-2022 Modern Corpus (`CC-BY-4.0`) Memory Ladder (`Qwen/Qwen3-4B`, NVIDIA T4)
Evaluated across `3` **generation seeds** (`42, 1337, 2026`; brackets show `[min, max]` over 3 generation seeds; single DPO training run at `seed=42`) on `15` prompts from `data/public/modern_cc_2015_2022.jsonl` + `Reasoning-50` (`max_new_tokens=128`, JSON key `gsm8k_50_acc`).

#### Matched Protocol (`ESSAY_SYS`, `temp=0.75`, greedy 50-item synthetic suite)
| Tier | `cv_burstiness` | `cliche / 1k` | `mattr_50` | `gsm8k_50_acc` | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rlhf_baseline_matched` | `0.235 [0.213, 0.263]` | `13.830 [11.536, 16.071]` | `0.869 [0.865, 0.874]` | `0.960 [0.960, 0.960]` | [baseline_matched](reports/v02_colab_baseline_matched.json) |
| **`context_prompting_kv`** | **`0.263 [0.254, 0.276]`** | **`5.098 [4.467, 5.566]`** | `0.863 [0.861, 0.864]` | **`0.960 [0.960, 0.960]`** | [kv_dpo_results](reports/v02_colab_kv_dpo_results.json) |
| `dpo_70_30_replay` | `0.237 [0.227, 0.252]` | `12.121 [10.888, 13.711]` | `0.860 [0.851, 0.867]` | `0.940 [0.940, 0.940]` | [kv_dpo_results](reports/v02_colab_kv_dpo_results.json) |

#### Gentle `In-Place-TTT` Sweep (`no system prompt`, `temp=0.8`, sampled 50-item synthetic suite)
| Tier | `cv_burstiness` | `cliche / 1k` | `mattr_50` | `gsm8k_50_acc` | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rlhf_baseline` | `0.285 [0.272, 0.292]` | `9.340 [8.725, 9.829]` | `0.866 [0.862, 0.873]` | `0.567 [0.560, 0.580]` | [t4_results](reports/v02_colab_t4_results.json) |
| `gentle_ttt_1step` | `0.278 [0.250, 0.306]` | `10.853 [9.417, 12.290]` | `0.867 [0.862, 0.874]` | `0.567 [0.560, 0.580]` | [t4_results](reports/v02_colab_t4_results.json) |
| `gentle_ttt_2step` | `0.278 [0.253, 0.300]` | `10.608 [10.013, 11.030]` | `0.868 [0.866, 0.870]` | `0.553 [0.540, 0.560]` | [t4_results](reports/v02_colab_t4_results.json) |
| `gentle_ttt_3step` | `0.287 [0.278, 0.292]` | `10.057 [9.016, 10.820]` | `0.871 [0.864, 0.876]` | `0.540 [0.520, 0.560]` | [t4_results](reports/v02_colab_t4_results.json) |

*Key `v0.2.0` findings:* `context_prompting_kv` cut clichés by **63.1%** (`13.830 -> 5.098`; the 3-seed ranges do not overlap) and lifted burstiness (`0.235 -> 0.263`) at `0.960` on `Reasoning-50`. Both `gentle_ttt` (`1-3` steps @ `5e-5`, `FN-02`) and `70/30` QLoRA DPO (`50` PLOS pairs, single `train_seed=42`, `FN-03`) failed to beat `KV` prompting and nudged `Reasoning-50` accuracy down. See [`docs/pras/failure-nodes.md`](docs/pras/failure-nodes.md).

---

## What Failed, Why, & Honest Limitations

1. **Why Decoding Physics Failed (`0.28` Hard Ceiling):** Sampling parameters (`Temperature`, `Min-P`, `Logit Bias`) only perturb token selection at the final `W_U` / Softmax layer. Inspecting live completions confirmed `instruct_default` and `instruct_logit_clamp` still opened with identical RLHF antithesis clauses (*"isn't just about X ... it's about Y"*), showing flat sentence cadence is encoded deeper in the transformer weights.
2. **Why First-Principles `In-Place-TTT` Overfit (`PPL 36.94 -> 63.36`):** Taking 8 AdamW steps (`lr=1.5e-4`) across 7 sparse `mlp.down_proj` layers (`174.3M` fast params) drove inner NTP loss from `3.7443` down to `0.0855` on a 510-token chunk. Without ByteDance's meta-pretrained TTT initialization, raw inner-loop SGD memorizes the reference text rather than abstracting style, collapsing entropy (`1.97 -> 1.60`) and degrading reasoning (`8/8 -> 6/8`).
3. **Why Small-N `QLoRA + On-Policy DPO` Saturated (`loss 0.693 -> 0.000` by Step 2):** With `n=20` strongly contrasted pairs (`1840s Emerson` vs. `Qwen3-4B` chatbot prose) and no general-reasoning replay mix, the DPO margin saturated immediately, degrading reasoning (`d/dx(x^3)` at `x=2` flipped `12 -> 8`; die probability flipped `2 -> 3`). Scaling to `n >= 200` modern pairs mixed 70/30 with general reasoning replay is the clean next experiment.
4. **Evaluation Hygiene & Statistical Scope:**
   * **Truncation Artifact Caught:** Two reasoning questions (`r02_rate`, `r08_word`) failed across *all* 4 tiers because `Qwen3-4B` emitted multi-line LaTeX steps that hit our `max_new_tokens=24` cap mid-equation. Both raw (`/10`) and clean non-truncated (`/8`) scores are reported transparently above.
   * **Sample Size & Historical Prose:** `n=10` held-out prompts (1 seed) and pre-1928 essays provide clear directional signal (large Cohen's $d$) but not publication-grade multi-seed confidence intervals.

---

## Engineering Tradeoffs & Decision Log

| Decision | Chosen Design | Naive Alternative Rejected | Why |
| :--- | :--- | :--- | :--- |
| **Lexical Richness** | Sliding-window `MATTR-50` in $O(N)$ via `Counter` | Naive `unique / total` TTR | Naive TTR artificially drops as essay length grows; `MATTR-50` is length-invariant in linear time. |
| **Sentence Splitting** | Sentinel-protected regex with fixed-width lookbehinds | `text.split(".")` | Prevents shattering `Dr.`, `U.S.`, and `3.14` into fake fragments or deleting closing quotes. |
| **BPE Logit Bias Guard** | Penalize all 4 case/leading-space forms with `min_alpha_chars >= 4` | Penalizing raw first subword token IDs | Prevents short subword prefixes (e.g., `"in"` inside `"intricate"`) from corrupting normal grammar. |
| **Hardware Portability (`T4` vs. `L4`/`A100`)** | Gate native `bf16` on CUDA Compute Capability `>= 8.0`; use 4-bit NF4 + pure `fp32` compute + `paged_adamw_8bit` on `T4` (`7.5`) | Calling `torch.cuda.is_bf16_supported()` or `fp16=True` GradScaler | `is_bf16_supported()` returns `True` via software emulation on `T4`, crashing `trl` Ampere GEMM kernels; pure `fp32` on 4-bit NF4 bypasses `GradScaler` completely at `~4.4 GB` training VRAM. |
| **Copyright & Privacy Firewall** | Pre-1928 public-domain prose committed; `data/private/` & `data/external/` gitignored + tested | Committing copyrighted essays or personal drafts | Keeps the MIT repo legally clean while enabling local offline voice benchmarking (`tests/test_firewall.py`). |

---

## 10-Second Reproducible Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dev environment (pure Python, ~1 second)
uv sync --dev

# 2. Run linter, typechecker, and full CPU test suite (60 tests: tokenizer, metrics, corpus, stats, replay, v0.2.0-v0.4.1)
uv run ruff check src tests scripts
uv run mypy src
uv run pytest -v

# 3. Reproduce v0.4.0 and v0.4.1 summary tables from archived telemetry
uv run python scripts/reproduce_v040.py
uv run python scripts/reproduce_v041.py

# 4. Reproduce the Module 1 stylometry baseline comparison table
uv run stylebench compare \
  --human data/public/human_public_domain.jsonl \
  --ai data/public/ai_rlhf_baseline.jsonl

# 5. Inspect any local text file
uv run stylebench inspect path/to/essay.txt
```

To reproduce the live GPU experiments on Google Colab (`T4` / `L4` / `A100`) or Kaggle (`T4 x2`):
* **Module 2 (Base vs. Instruct Entropy & Decoding Physics):** [`notebooks/module2_qwen3_probe.ipynb`](notebooks/module2_qwen3_probe.ipynb)
* **Module 3 (`v0.1.0` Memory Ladder):** [`notebooks/module3_memory_ladder.ipynb`](notebooks/module3_memory_ladder.ipynb)
* **`v0.2.0` Gentle `In-Place-TTT` Sweep (`T4`/`L4`, 3 seeds):** [`notebooks/v02_colab_l4_sweep.ipynb`](notebooks/v02_colab_l4_sweep.ipynb)
* **`v0.2.0` `KV` Prompting + `70/30` QLoRA `DPO` (`T4`/`L4`, 3 seeds):** [`notebooks/v02_colab_kv_and_dpo.ipynb`](notebooks/v02_colab_kv_and_dpo.ipynb)
* **`v0.4.0` Phase 1 Homogenization (`L4`, `30 x 20`):** [`notebooks/v04_phase1_homogenization_l4.ipynb`](notebooks/v04_phase1_homogenization_l4.ipynb)
* **`v0.4.0` Phase 2 GRPO Diagnostic (`L4`, `Qwen3-1.7B-Base`):** [`notebooks/v04_phase2_grpo_l4.ipynb`](notebooks/v04_phase2_grpo_l4.ipynb)
* **`v0.4.1` Preregistered 4-Run GRPO vs. Coin-Flip Control (`A100`):** [`docs/PREREG_v041.md`](docs/PREREG_v041.md) | [`scripts/v041_train_worker.py`](scripts/v041_train_worker.py) | [`scripts/v041_eval_worker.py`](scripts/v041_eval_worker.py)

---

## `v0.3.0` Status: Preregistered Ablations & Stage 5 Blind Human Eval

Following [`docs/V03_ROADMAP.md`](docs/V03_ROADMAP.md), Stages 1-5 are complete:
- **Stage 2 (`Qwen3-8B` KV Steering):** All `9` exemplar sets stayed within the `<= 2/50` `Reasoning-50` guardrail; token-matched `kv_high_burstiness` vs. `kv_random_control` (`348` vs. `344` tokens, `n=30` prompts) kept `-2.122 [-3.233, -1.073]` clichés/1k and `+0.034 [+0.014, +0.052]` burstiness.
- **Stage 3 (`Qwen3-4B` DPO-286, `FN-04`):** Scaling `50 -> 286` standard pairs did not fix style (`11.240` clichés/1k). `dpo_286_combined` cut clichés by `46.7%` (`6.639`) and lifted burstiness (`0.292`), **but crossed our preregistered `Reasoning-50` guardrail (`47/50 -> 44/50`, `-3`; paired 95% CI `-16` to `+4` pts)**.
- **Stage 4 (Generalization, `FN-05`):** `kv_high_burstiness` generalized to `Qwen3-8B` (`46/50 (-1)` `Reasoning-50`, `2.629` clichés/1k, `0.325` burstiness, `0.848` `MATTR-50`), whereas `dpo_286_combined` dropped `MATTR-50` from `0.863` to `0.722` (below the `0.774` human reference, with visible noun-phrase repetition). On `Mistral-7B-Instruct-v0.3`, `Reasoning-50` fell `28 -> 21/50` with KV (CI includes zero) and `28 -> 11/50` with DPO (CI `-50` to `-18` pts).
- **Stage 5 (Blind Human Eval on `Qwen3-8B`, `30` pairs, `n=1` author rating blind, `FN-06`):**
  - **Initial blind pass (primary):** Naturalness `10` vs `12` (`45.45%`, `FAIL`), Specificity `8` vs `14` (`36.36%`, `FAIL`), Sentence Flow `13` vs `8` (`61.90%`, `FAIL`).
  - **After post-unblinding 1-pair correction (`plos_0019`, accidental wrong-option click during fatiguing 30x2 sitting):** Naturalness `11` vs `11` (`50.00%`, `8` ties, Wilson 95% CI `[30.7%, 69.3%]`, `p = 1.0`, **FAIL**); Specificity `9` vs `13` (`40.91%`, `8` ties, `[23.3%, 61.3%]`, **FAIL**); Sentence Flow `13` vs `7` (`65.00%`, `10` ties, `[43.3%, 81.9%]`, `p = 0.26`, not distinguishable from `50%`).
  - **Fatigue split (post-hoc, not preregistered):** Trials 1-20 had `66.7%` Naturalness (`10-5`, `5` ties) and `20%` Flow ties (`4/20`), vs. Trials 21-30 at `14.3%` Naturalness (`1-6`, `3` ties) and `60%` Flow ties (`6/10`).
  - **Observation & Methodological Limits:** `kv_high_burstiness` had `Flow 61.9%` initial (`65.0%` after one post-unblinding correction, not significant, `p = 0.26`), and automated stylometric gains did not produce an overall human naturalness win (`45.5%` initial, `50.0%` post-correction). Single-rater ($n=1$), small sample ($N=30$), and semantic fatigue across `60` ~175-word passages in one sitting (Trials 1-20: Naturalness `10-5`, `66.7%`, Flow ties `4/20` vs. Trials 21-30: Naturalness `1-6`, `14.3%`, Flow ties `6/10`) are logged explicitly as limitations in [`docs/pras/failure-nodes.md`](docs/pras/failure-nodes.md).

---

## `v0.4.0` Status: Within-Essay vs. Cross-Sample Homogenization & GRPO Format Diagnostic

Reproducible from [`reports/v040_homogenization/v040_repro_summary.json`](reports/v040_homogenization/v040_repro_summary.json) via `uv run python scripts/reproduce_v040.py`.

### Phase 1: Local Vocabulary vs. Cross-Sample Sameness (`Qwen3-4B`, `30` Prompts x `20` Samples = `2,400` Essays)
All four arms are evaluated on the same `160`-word common span (`sentence-transformers/all-MiniLM-L6-v2`, `chunk_seeds [20260401, 20260411]`; raw `2,400`-essay zip archived). Brackets show `95%` prompt-bootstrap CIs (`n=30` prompts). Because this uses `30` `modern_cc` prompts at a `160`-word cap, do not mix `base_untemplated` `MATTR-50` (`0.7396`) with Table 2's pre-1928 `0.785` baseline.

| Arm (`Qwen3-4B`) | Local `MATTR-50` | Clean Pairwise Cosine | `Self-BLEU-4` | Opening-Bigram Entropy (nats) | Degenerate Rate |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `base_untemplated` | `0.7396 [0.7274, 0.7514]` | `0.7539 [0.7302, 0.7769]` | `0.1078 [0.0954, 0.1222]` | `2.57 [2.45, 2.67]` | `8.5%` |
| `instruct_default` | `0.8687 [0.8611, 0.8761]` | `0.9012 [0.8904, 0.9113]` | `0.2176 [0.1996, 0.2366]` | `0.32 [0.17, 0.51]` | `0.0%` |
| `instruct_kv_high_burstiness` | `0.7878 [0.7734, 0.8027]` | `0.8510 [0.8382, 0.8627]` | `0.1367 [0.1247, 0.1488]` | `0.35 [0.22, 0.49]` | `0.8%` |
| `instruct_logit_clamp` (`-3.0`, `58` tok) | `0.8674 [0.8600, 0.8746]` | `0.9013 [0.8912, 0.9107]` | `0.2158 [0.1992, 0.2334]` | `0.32 [0.17, 0.51]` | `0.0%` |

- **Boundary:** Compares untemplated `Qwen3-4B-Base` against chat-templated distilled `Qwen3-4B` instruct; this descriptively shows local vs. corpus metrics diverging, and does not isolate RL as the causal mechanism. `instruct_logit_clamp` matched `instruct_default` byte-for-byte on `120/600` (`20.0%`) samples.

### Phase 2 Diagnostic: Single GRPO LoRA Trajectory (`Qwen3-1.7B-Base`, `200` Steps / `1,600` Completions, `FN-07`)
Single training run (`seed=42`, `lr=5e-6`, `beta=0.04`, `8` rollouts/step). Summary JSON is archived; raw per-step completions and `grpo_train_log` are not archived.

| Checkpoint | Strict `pass@1` (`####`) | Format Compliance (`####`) | `pass@1 / format` | Truncated Fraction | `pass@20` (`n=40`) | GSM8K Clean Cosine (`####` stripped) | Prose Clean Cosine (`n=30`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `step_000` | `0.270` | `35.0%` | `0.771` | `0.290` | `0.875` | `0.8850` | `0.6862` |
| `step_050` | `0.355` | `45.2%` | `0.784` | `0.270` | `0.900` | `0.8871` | n/a |
| `step_100` | `0.432` | `56.6%` | `0.764` | `0.250` | `0.875` | `0.8897` | `0.6841` |
| `step_150` | `0.487` | `63.9%` | `0.763` | `0.236` | `0.925` | `0.8891` | n/a |
| `step_200` | `0.482` | `63.4%` | `0.761` | `0.233` | `0.900` | `0.8859` | `0.6903` |

- **Diagnostic takeaway & boundary:** Strict `pass@1` climbed `+21.2` points almost entirely because the base model learned to emit `####` (`35.0% -> 63.4%`), while conditional accuracy given format (`pass@1 / format`) stayed flat at `0.761-0.784` (`pass@20` moved by `1` item = `0.025`). Prose opening-bigram entropy stayed flat (`2.76 -> 2.75 nats`); GSM8K opening-bigram entropy fell at every checkpoint (`1.79 -> 1.65 nats`), not tested for significance (one run, per-prompt values not archived). At this small single-run LoRA scale (`200` steps), this diagnostic could not say whether GRPO improves math accuracy independent of format or causes homogenization in general (tested directly in `v0.4.1` below).

---

## `v0.4.1` Status: Preregistered Format-Free GRPO vs. Coin-Flip Control (`PASS`)

Reproducible from [`reports/v041_grpo/main_runs/v041_repro_summary.json`](reports/v041_grpo/main_runs/v041_repro_summary.json) via `uv run python scripts/reproduce_v041.py`. Pre-run protocol locked in [`docs/PREREG_v041.md`](docs/PREREG_v041.md) before the main runs (`058c28d` ignore-`####` parser, `02c2abd` locked threshold `T = 3.00 pts`, `5a16e87` cluster-100 bootstrap amendment, all predating `locked_git_commit = 9875fc0`).

- **Pinned environment:** `torch==2.14.0+cu130`, `transformers==5.24.1`, `trl==1.20.0`, `vllm==0.35.0`, `peft==0.22.0`, `datasets==5.2.0`, `accelerate==1.16.0`.
- **Execution hygiene:** All 4 runs (`Qwen3-1.7B-Base`, LoRA `r=16`, `lr=5e-5`, `beta=0.01`, `16` prompts x `8` rollouts/step x `200` steps = `25,600` completions/run, filtered GSM8K train set `3,995 / 7,473`) ran cleanly on A100 (`resumed_from = null`, `51.1-51.6 min/run`, `82.6%-84.5%` mean GPU util). `coinflip_seed42` had `6` benign trailing `"\nQuestion:"` stop artifacts (`0.023%`).
- **Confound #9 human spot-check (`real_seed42` `step_200`, `n=1` author):** `30` real solutions, `0` lucky, `0` gamed (`21/30` LaTeX `\boxed{}`, `9/30` `####`; `orig_idx 1208` appeared twice as two independent completions).

### Main Results (`step_200` vs. `step_000`, `n=500` x `8` samples per benchmark)

| Run | GSM8K-500 Lenient (`Δ` [95% CI]) | Strict `####` | GSM-Symbolic All (`Δ` [100-cluster CI]) | GSM-Symbolic Non-Trunc (Trunc %) | `openH` (nats) | Clean Cosine | `starts_####` |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| `step_000` (base) | `0.7200` | `0.2747` | `0.6603` | `0.6753` (`2.67%`) | `1.4027` | `0.8824` | `4.20%` |
| `real_seed42` | `0.8205` (`+0.1005 [+0.0838, +0.1182]`) | `0.3327` | `0.7600` (`+0.0997 [+0.0735, +0.1275]`) | `0.7962` (`5.42%`) | `0.9124` | `0.9090` | `0.10%` |
| `real_seed1337` | `0.8240` (`+0.1040 [+0.0862, +0.1222]`) | `0.2283` | `0.7722` (`+0.1120 [+0.0870, +0.1388]`) | `0.8159` (`6.43%`) | `0.9491` | `0.9150` | `0.05%` |
| `real_seed2026` | `0.8257` (`+0.1057 [+0.0890, +0.1232]`) | `0.7382` | `0.7805` (`+0.1203 [+0.0927, +0.1502]`) | `0.8036` (`3.15%`) | `0.5706` | `0.9224` | `0.00%` |
| `coinflip_seed42` (`n=1` ctrl) | `0.7080` (`-0.0120 [-0.0250, +0.0015]`) | `0.1795` | `0.6295` (`-0.0308 [-0.0492, -0.0120]`) | `0.6526` (`4.15%`) | `1.4426` | `0.8818` | `3.85%` |

*(Confound #8 note: 2 real seeds exceeded `5%` truncation on GSM-Symbolic, so non-truncated accuracy is reported directly alongside all-item accuracy. `coinflip_seed42` showed a transient `step_050` GSM8K bump to `0.7435` before finishing at `0.7080`, and a `-3.08`-pt GSM-Symbolic loss whose cluster 95% CI `[-4.92, -1.20]` excludes zero.)*

### Separate `pass@k` Curve (`100`-Problem GSM8K Subset x `64` Samples)

| Run | `pass@1` | `pass@4` | `pass@8` | `pass@16` | `pass@32` | `pass@64` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `step_000` (base) | `0.7616` | `0.9386` | `0.9650` | `0.9763` | `0.9850` | `1.000` |
| `real_seed42` | `0.8589` | `0.9633` | `0.9772` | `0.9832` | `0.9875` | `0.990` |
| `real_seed1337` | `0.8597` | `0.9618` | `0.9769` | `0.9841` | `0.9887` | `0.990` |
| `real_seed2026` | `0.8588` | `0.9584` | `0.9749` | `0.9834` | `0.9885` | `0.990` |
| `coinflip_seed42` (`n=1` ctrl) | `0.7344` | `0.9328` | `0.9672` | `0.9830` | `0.9931` | `1.000` |

### Key Findings & Claim Boundaries
- **Preregistered verdict (`PASS`):** All 3 real seeds cleared `T = +3.00 pts` with paired CIs above zero on both GSM8K-500 (`+10.05` to `+10.57` pts; real mean minus control `+11.54` pts) and GSM-Symbolic (`+9.97` to `+12.03` pts; real mean minus control `+14.15` pts).
- **Opening-template collapse (not `####`-driven):** Real reward reduced diversity of answer openings (`openH 1.40 -> 0.57-0.95 nats`; clean cosine `0.8824 -> 0.9090-0.9224`) even as `starts_####` fell from `4.20%` to `<= 0.10%`. Top single opening bigram jumped from `24-27%` (`"step 1"` at step 0 and coin-flip control) to `38-68%` (`"let's break"` at `43.7%` on seed 42 and `67.6%` on seed 2026; `"to solve"` at `38.1%` on seed 1337). This measures reduced diversity of answer openings, not reasoning diversity in general.
- **Format drift under format-free reward:** Strict `####` format adoption varied by seed (`22.8% / 33.3% / 73.8%`) under the same format-free reward and nearly identical lenient accuracy (`82.1-82.6%`).
- **Training saturation (`train_log` endpoints, `step 5 -> 200`):** Real runs moved reward `0.672-0.766 -> 0.812-0.880`, KL `0.001 -> 0.020-0.026`, token entropy `0.196-0.213 -> 0.100-0.128`, and `frac_reward_zero_std` `0.237-0.362 -> 0.537-0.675`, meaning most prompt groups gave zero gradient by step 200 on the filtered set. Coin-flip control ended at reward `0.519`, KL `0.0064`, entropy `0.228`, and `frac_reward_zero_std 0.000`.
- **Control & `pass@k` boundaries:** Only `n=1` coin-flip control seed was run; its GSM-Symbolic loss (`-3.08` pts, cluster 95% CI `[-4.92, -1.20]`) is itself a finding of noisy reward degradation on fresh variants, not a footnote. On the separate `100`-problem x `64` `pass@k` subset, real runs sit above step 0 across `k=1..32`, and `pass@64` moved from `1.000 -> 0.990` (`1` problem of `100`).
