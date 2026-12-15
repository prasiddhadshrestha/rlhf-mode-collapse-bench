# Technical Dossier: `rlhf-mode-collapse-bench` (`v0.1.0` -> `v0.2.0`)

*Single-file technical context packet for external study threads (ChatGPT / fresh agent sessions). Covers architecture, exact modules, parameters, datasets, `v0.1.0` empirical baseline, `v0.2.0` changes (`PR #1-#5` through `aad4a86`), and verified `v0.2.0` `T4` GPU results.*
*(Historical naming note: the 50-item synthetic reasoning suite referred to as `GSM8K-50` / `GSM8K` in this archived dossier was renamed `Reasoning-50` in current prose.)*

---

## 1. Core Research Question & Scope
- **Repo:** `https://github.com/prasiddhadshrestha/rlhf-mode-collapse-bench` (`PUBLIC`, MIT License)
- **Hypothesis:** Post-training alignment (`RLHF`) improves instruction following and safety while compressing stylistic diversity (`mode collapse`: lower next-token entropy, lower sentence-length variance, higher cliché convergence).
- **Engineering Question:** Can we recover human-like stylistic diversity on `Qwen/Qwen3-4B` (4-bit NF4 quantization on single-GPU `L4`/`T4`) **without** degrading mathematical/logical reasoning accuracy (`GSM8K` suite)?
- **4-Tier Memory Ladder Evaluated:**
  1. **Decoding Physics** (`probe/decoding.py`) — inference-time temperature / `Min-P` / repetition / logit-bias adjustments (no weight changes).
  2. **Context Prompting (`KV`)** — in-context human prose exemplars in prompt/KV cache.
  3. **Fast Weights (`train/ttt.py`)** — temporary In-Place Test-Time Training (`In-Place-TTT`) on sparse MLP `down_proj` matrices, restored after generation.
  4. **Slow Weights (`train/dpo.py` + `train/replay.py`)** — QLoRA Direct Preference Optimization (`DPO`) with style/reasoning-replay mixing.

---

## 2. Empirical Baseline (`v0.1.0` Findings on `Qwen/Qwen3-4B`, Colab Pro `T4`)
- **Quantization / Compute:** 4-bit NF4 (`BitsAndBytesConfig`) with `fp32` compute (`paged_adamw_8bit` for training) on `Qwen/Qwen3-4B`.
- **Base vs. RLHF Collapse Observed:** `-33.2%` next-token entropy drop (`2.96 -> 1.98 nats`), `+76.3%` perplexity shift on human prose, `0.28` burstiness ceiling on baseline RLHF outputs.
- **Memory Ladder Shootout (`v0.1.0`, `8`-item reasoning suite):**
  - `context_prompting_kv`: broke the `0.28` burstiness ceiling (`0.362` burstiness, `-79.7%` clichés, `8/8` reasoning accuracy).
  - Naive `In-Place-TTT` (`inner_steps=8`, `ttt_lr=1.5e-4`): overfit/memorized reference chunk (`loss 3.74 -> 0.0855`, PPL `63.36`, reasoning accuracy dropped `8/8 -> 6/8`).
  - `QLoRA + On-Policy DPO` (`n=20` style-only pairs): lifted entropy (`1.97 -> 2.10`) but saturated in `2` steps (`0.693 -> 0.000`) and dropped reasoning accuracy (`8/8 -> 6/8`).
- **Why `v0.2.0` Was Built:** Fix `4` methodological gaps exposed by `v0.1.0`:
  1. `v0.1.0` human corpus (`human_public_domain.jsonl`) used `1895-1909` public-domain prose (Mark Twain / G.K. Chesterton), introducing era drift.
  2. `v0.1.0` used `1` random seed per run (no confidence intervals).
  3. `v0.1.0` reasoning check had only `8-10` items and short generation limits.
  4. `v0.1.0` `TTT` (`8` steps @ `1.5e-4`) and style-only `DPO` (`n=20`) both dropped reasoning IQ (`8/8 -> 6/8`).

---

## 3. Repository Architecture & Module Map (`src/stylebench/`)

### Core Stylometry & Corpus Modules
- **`metrics.py`**:
  - `cv_burstiness`: `stdev(sentence_lengths) / mean(sentence_lengths)`.
  - `MATTR-50`: moving-average type-token ratio over a `50`-word sliding window (`O(N)` with zero-count dictionary eviction fixed in `PR #1`).
  - `cliche_per_1k_words`: inflection-aware RLHF cliché density per 1,000 words.
  - Punctuation/symmetry rates (including 3-part triads).
- **`tokenizer.py`**:
  - Deterministic sentence splitter preserving abbreviations/decimals/quotes/paragraph breaks, plus word tokenizer preserving contractions/hyphens.
- **`benchmark.py`**:
  - `load_jsonl()`, `compare_corpora()`, Cohen's `d` effect size calculation.
- **`corpus.py` (`PR #2`, `v0.2.0`)**:
  - `ALLOWED_LICENSES`: `cc0`, `cc-by`, `cc-by-4.0`, `cc-by-3.0`, `mit`, `public domain`.
  - `load_modern_corpus(path, min_year=2005, max_year=2022, min_words=80)`: enforces pre-Nov-2022 publication year, permissive license, minimum length, and whitespace-normalized SHA-256 deduplication (`normalize_text_hash`).
  - `assert_disjoint_splits(train_records, eval_records)`: raises `ValueError` on any record ID or normalized text SHA-256 overlap.
  - `summarize_corpus_provenance()`: computes count, year bounds, license counts, and corpus SHA-256 fingerprint.
- **`stats.py` (`PR #3`, `v0.2.0`)**:
  - `DEFAULT_SEEDS = (42, 1337, 2026)`.
  - `bootstrap_ci(values, n_resamples=2000, confidence=0.95, seed=42)`: deterministic percentile bootstrap CI (`mean [lower, upper]`). Note: when `n=3` seed averages, resampling produces a coarse discrete interval; smoother when applied to per-document/per-item scores.
  - `aggregate_seed_runs(seed_metrics)`: computes `BootstrapCI` per metric key across seeds.

### Probe & Training Ladder Modules
- **`probe/` (`decoding.py`, `perplexity.py`, `prompts.py`, `runner.py`)**:
  - Next-token entropy/perplexity measurement, prompt alignment (`human_public_domain.jsonl`), and logit-bias / decoding sweeps.
- **`train/reasoning_eval.py` (`PR #3`, `v0.2.0`)**:
  - `RECOMMENDED_MAX_NEW_TOKENS = 128` (prevents mid-CoT truncation).
  - `REASONING_QUESTIONS` (`v0.1` 10-item suite) + `EXTENDED_REASONING_SUITE` (`v0.2` `50`-item `GSM8K`-style deterministic arithmetic/algebra/rate word problems with `extract_numeric_answer()`).
- **`train/ttt.py` (`PR #4`, `v0.2.0`)**:
  - `select_ttt_layer_indices(num_layers, stride=6, include_last=True)`: selects sparse transformer blocks (`[0, 6, 12, 18, 24, 30, 35]` for 36-layer `Qwen3-4B`).
  - `InPlaceTTTAdapter`: snapshots selected `model.model.layers[idx].mlp.down_proj.weight` tensors to CPU RAM, runs NTP gradient descent on reference prose, and restores exact original weights in `restore_weights()`.
  - `gentle_ttt_sweep_configs(steps=(1, 2, 3), ttt_lr=5e-5)`: replaces `v0.1.0` `8`-step `1.5e-4` config with low-step, low-LR sweep configs.
- **`train/replay.py` & `train/dpo.py` (`PR #4`, `v0.2.0`)**:
  - `build_reasoning_replay_pairs(count=15, seed=42)`: generates deterministic arithmetic DPO pairs (`chosen` with step-by-step `#### <ans>`, `rejected` wrong integer) verified disjoint from `EXTENDED_REASONING_SUITE`.
  - `mix_style_and_reasoning_pairs(style_pairs, replay_pairs, style_ratio=0.70, total_pairs=50, seed=42)`: mixes exact `35` style + `15` reasoning pairs (`70/30`), verifies zero overlap with `EXTENDED_REASONING_SUITE`, and shuffles deterministically.
- **`v02_runner.py` (`PR #5`, `v0.2.0`)**:
  - `build_v02_sweep_plan(eval_corpus_path, modern_strict=False, train_corpus_path=None)`: CPU preflight validator producing `V02SweepPlan` (`seeds`, `eval_doc_count`, `reasoning_question_count=50`, `max_new_tokens=128`, `ttt_configs`, `dpo_total_pairs=50`, `dpo_replay_pairs=15`).
  - `run_dry_benchmark()`: CPU stylometry + 3-seed CI formatting preview.

---

## 4. Datasets & Execution Artifacts
- **`data/public/human_public_domain.jsonl`**: `10` `1895-1909` public-domain prose essays (`v0.1.0`).
- **`data/public/train_human_disjoint.jsonl`**: `v0.1.0` disjoint train split.
- **`data/public/ai_rlhf_baseline.jsonl`**: baseline RLHF model outputs.
- **`data/public/modern_cc_2015_2022.jsonl`** (`bcde14c`, curated via `scripts/curate_modern_corpus.py`):
  - `30` pre-Nov-2022 PLOS `CC-BY-4.0` prose abstracts (`2017-2022`, `sha256=ea66976451551418`).
- **`data/public/train_modern_cc_disjoint.jsonl`** (`bcde14c`):
  - `300` disjoint pre-Nov-2022 PLOS `CC-BY-4.0` prose abstracts (`2016-2022`, `sha256=f4eda48f4f9c0c83`).
- **`notebooks/v02_colab_l4_sweep.ipynb`** (`3c765c8`):
  - Colab `L4`/`T4` 3-seed GPU sweep notebook running `rlhf_baseline` + `gentle_ttt_1step/2step/3step` + `EXTENDED_REASONING_SUITE` (`50` items) -> `reports/v02_colab_t4_results.json`.
- **`notebooks/v02_colab_kv_and_dpo.ipynb`** (`4148f71`):
  - Colab `T4`/`L4` 3-seed GPU sweep notebook running `context_prompting_kv` + `dpo_70_30_replay` (`35` on-policy style pairs + `15` reasoning replay pairs) with greedy `GSM8K-50` -> `reports/v02_colab_kv_dpo_results.json` (plus matched baseline in `reports/v02_colab_baseline_matched.json`).
- **`Dockerfile` & `.dockerignore`** (`PR #5`): reproducible container environment.
- **Test Status (`2026-12-02`):** `41/41` `pytest` passing, `0` `ruff` errors, GitHub Actions CI green.

---

## 5. Chronological Change Log (`v0.1.0` -> `v0.2.0` Pre-GPU)
1. `PR #1` (`da052b6`): Fixed MATTR-50 zero-count dictionary eviction invariant + test.
2. `PR #2` (`dd9265e`): Added `corpus.py` (`2005-2022` permissive-license bouncer + SHA-256 split-disjointness).
3. `PR #3` (`1ac8f06`): Added `stats.py` (3-seed bootstrap `95% CI`) + `EXTENDED_REASONING_SUITE` (`50`-item `GSM8K`, `128` tokens).
4. `PR #4` (`47abae0`): Added `gentle_ttt_sweep_configs()` (`1-3` steps @ `5e-5`) and `replay.py` (`70/30` style/reasoning DPO mixer).
5. `PR #5` (`7430d15`): Added `Dockerfile`, `.dockerignore`, `v02_runner.py`, and `test_v02_runner.py`.
6. `582c05f`: Added `docs/pras/00..05` technical notes, `scripts/curate_modern_corpus.py`, and validated `modern_cc_2015_2022.jsonl` + `train_modern_cc_disjoint.jsonl`.
7. `a56b1c3`: Added `notebooks/v02_colab_l4_sweep.ipynb` for Colab `L4`/`T4` execution.

---

## 6. Verified `v0.2.0` GPU Results (Colab `T4`, `3` Seeds)
- **Matched Protocol (`ESSAY_SYS`, `temp=0.75`, greedy `GSM8K-50`, `15` PLOS prompts):**
  - `rlhf_baseline_matched`: `cv_burstiness=0.235 [0.213, 0.263]`, `cliche_per_1k=13.830 [11.536, 16.071]`, `mattr_50=0.869 [0.865, 0.874]`, `gsm8k_50_acc=0.960 [0.960, 0.960]`.
  - `context_prompting_kv`: **`cv_burstiness=0.263 [0.254, 0.276]`**, **`cliche_per_1k=5.098 [4.467, 5.566]`** (`-63.1%`), `mattr_50=0.863 [0.861, 0.864]`, **`gsm8k_50_acc=0.960 [0.960, 0.960]`**.
  - `dpo_70_30_replay` (`50` pairs, `2` epochs, `lr=5e-5`, `train_loss=0.0511`, `peak_train_vram_mb=4378.1`): `cv_burstiness=0.237 [0.227, 0.252]`, `cliche_per_1k=12.121 [10.888, 13.711]`, `mattr_50=0.860 [0.851, 0.867]`, `gsm8k_50_acc=0.940 [0.940, 0.940]` (`FN-03`).
- **Gentle `In-Place-TTT` Sweep (`no system prompt`, `temp=0.8`, sampled `GSM8K-50`, `reports/v02_colab_t4_results.json`):**
  - `rlhf_baseline`: `0.285` burstiness, `9.340` clichés/1k, `0.567` `GSM8K-50`.
  - `gentle_ttt_1step` -> `gentle_ttt_3step`: `0.278-0.287` burstiness, `10.057-10.853` clichés/1k, `GSM8K-50` `0.567 -> 0.553 -> 0.540` (`FN-02`).
- **Conclusion:** `context_prompting_kv` is the only `v0.2.0` tier that decisively cut clichés (`-63.1%`) with non-overlapping CIs and zero `GSM8K` loss. See `docs/pras/failure-nodes.md` for `FN-01`, `FN-02`, and `FN-03`.
2. Verify whether `gentle In-Place-TTT` (`1-3` steps @ `5e-5`) preserves `GSM8K-50` accuracy while improving `cv_burstiness` / `cliche_per_1k` on `modern_cc_2015_2022.jsonl`.
3. Update `README.md` with measured `v0.2.0` tables and tag `v0.2.0`.
