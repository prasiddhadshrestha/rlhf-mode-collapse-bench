# Failure Nodes (`rlhf-mode-collapse-bench`)

## FN-01: First-Pass Colab Notebook Symbol & 4-Bit `Params4bit` Mismatch
- **Observed:** The initial `v0.2.0` Colab sweep draft failed before running on two separate bugs: importing a nonexistent `score_document` helper and passing a 4-bit quantized model into `InPlaceTTTAdapter.adapt()`.
- **Root Cause:** `Params4bit` weights cannot take `requires_grad_(True)` for in-place gradient updates (`InPlaceTTTAdapter` requires `bf16` or `fp16` weights). The helper name was also guessed instead of verified against `metrics.py` (`analyze_text`).
- **Fix:** Switched TTT evaluation to `bf16`/`fp16` with strict VRAM release (`del model; gc.collect(); torch.cuda.empty_cache()`) before loading 4-bit `QLoRA` DPO, and verified every imported symbol against source before pushing (`3c765c8`, `8b5c7c7`).

## FN-02: Gentle TTT Does Not Recover Style
**Experiment:** `v0.2.0`, `Qwen/Qwen3-4B`, Colab `T4`, 3 seeds (`42, 1337, 2026`), `15` `modern_cc_2015_2022.jsonl` prompts + `50` `GSM8K` items ([v02_colab_t4_results.json](../../reports/v02_colab_t4_results.json)).

### Hypothesis
Reducing TTT intensity to 1-3 steps at a learning rate of `5e-5` would reduce the reasoning degradation observed in `v0.1.0` while recovering stylistic diversity.

### Result
The measured style metrics remained near baseline:
- **Burstiness (`cv_burstiness`):** `0.285 [0.272, 0.292]` baseline vs. `0.278-0.287` under TTT (`1-3` steps)
- **Clichés per 1,000 words (`cliche_per_1k`):** `9.340 [8.725, 9.829]` baseline vs. `10.057-10.853` under TTT
- **MATTR-50 (`mattr_50`):** `0.866 [0.862, 0.873]` baseline vs. `0.867-0.871` under TTT

`GSM8K` accuracy point estimates declined from `0.567 [0.560, 0.580]` (`56.7%`) at baseline to `0.553 [0.540, 0.560]` (`55.3%`) after 2 steps and `0.540 [0.520, 0.560]` (`54.0%`) after 3 steps.

### Interpretation
Gentler TTT did not produce a meaningful improvement in the measured style metrics. Reasoning accuracy point estimates declined with additional update steps.

This suggests the selected parameter updates (`mlp.down_proj` cross-entropy adaptation on reference prose) may affect reasoning before producing the desired stylistic change. The current evidence does not establish a general causal rule because the evaluation is small (`15` essay prompts, `50` `GSM8K` items, `n=3` seeds) and uncertainty remains substantial.

### Decision
Do not treat increasing TTT steps as a promising style-recovery strategy without further evidence. Investigate the adaptation objective, reference data, and selected layers before expanding the hyperparameter search.

### Open Question
Can style be changed through a more targeted adaptation signal without damaging capabilities that depend on the same model parameters?

## FN-03: 70/30 QLoRA DPO (`n=50`) Underperformed Context Prompting on Style and Nudged Reasoning Down
**Experiment:** `v0.2.0`, `Qwen/Qwen3-4B`, Colab `T4`, 3 seeds (`42, 1337, 2026`), `35` on-policy PLOS pairs + `15` reasoning replay pairs (`50` total, `2` epochs, `lr=5e-5`, `train_loss=0.0511`, `peak_train_vram_mb=4378.1`), matched against `rlhf_baseline_matched` and `context_prompting_kv` ([v02_colab_kv_dpo_results.json](../../reports/v02_colab_kv_dpo_results.json), [v02_colab_baseline_matched.json](../../reports/v02_colab_baseline_matched.json)).

### Result
- **Burstiness (`cv_burstiness`):** `0.237 [0.227, 0.252]` vs. `0.235 [0.213, 0.263]` baseline (`context_prompting_kv`: `0.263 [0.254, 0.276]`)
- **Clichés per 1,000 words (`cliche_per_1k`):** `12.121 [10.888, 13.711]` vs. `13.830 [11.536, 16.071]` baseline (`context_prompting_kv`: **`5.098 [4.467, 5.566]`**, `-63.1%`)
- **MATTR-50 (`mattr_50`):** `0.860 [0.851, 0.867]` vs. `0.869 [0.865, 0.874]` baseline
- **`Reasoning-50` (greedy):** `0.940 [0.940, 0.940]` (`47/50`) vs. `0.960 [0.960, 0.960]` (`48/50`) baseline and KV

### Interpretation
`context_prompting_kv` cut clichés by `63.1%` with non-overlapping CIs and zero `GSM8K` loss, whereas `70/30` QLoRA DPO on `50` pairs barely moved clichés (overlapping CIs), left burstiness flat, and lost 1 `GSM8K` item. Two likely causes: formal PLOS academic abstracts lack strong sentence-cadence contrast, and `50` pairs over `2` epochs saturated (`train_loss=0.0511`) without shifting underlying prose rhythm.

## FN-04: Combined Entropy + Cliché DPO-286 (`dpo_286_combined`) Tripped the `-3/50` Reasoning Guardrail
**Experiment:** `v0.3.0` Stage 3B, `Qwen/Qwen3-4B`, Colab `A100`, `286` pairs (`200` audited style + `86` replay), `30` eval prompts x `3` seeds, greedy `Reasoning-50` ([v03_stage3_dpo_ablation_results.json](../../reports/v03_stage3_dpo_ablation_results.json)).

### Result
- **`dpo_286_standard`:** `46/50 (-1)`, `11.240 [9.681, 12.755]` clichés/1k, `0.234 [0.221, 0.248]` burstiness (scaling `50 -> 286` did not improve style).
- **`dpo_286_entropy_only` (`lambda_ent=0.15`):** `45/50 (-2)`, `11.259` clichés/1k, `0.273` burstiness.
- **`dpo_286_cliche_only` (`lambda_cliche=0.50`):** `46/50 (-1)`, `10.255` clichés/1k, `0.232` burstiness.
- **`dpo_286_combined` (`0.15 / 0.50`):** Cut clichés by **`46.7%`** (`12.456 -> 6.639 [5.519, 7.892]`) and lifted burstiness (`0.234 -> 0.292 [0.271, 0.311]`), **but dropped `Reasoning-50` from `47/50 -> 44/50` (`delta = -3`)**, crossing our preregistered `<= 2/50` guardrail.

### Decision
Log as unacceptable reasoning degradation on `Qwen3-4B` under the preregistered contract; carry `dpo_286_combined` forward to Stage 4 (`Qwen3-8B` and `Mistral-7B-Instruct-v0.3`) strictly to test whether larger/other models absorb the combined regularizer without crossing `-3/50`.

## FN-05: Zero Generalization to `Mistral-7B-Instruct-v0.3` & `MATTR-50` Repetition Collapse
**Experiment:** `v0.3.0` Stage 4, `Qwen/Qwen3-8B` and `mistralai/Mistral-7B-Instruct-v0.3`, Colab `L4`, `30` prompts x `3` seeds, greedy `Reasoning-50` ([v03_stage4_generalization_results.json](../../reports/v03_stage4_generalization_results.json), [v03_stage4_raw_outputs.jsonl](../../reports/v03_stage4_raw_outputs.jsonl)).

### Result
- **`Qwen3-8B` `kv_high_burstiness`:** `46/50 (-1)`, `2.629` clichés/1k (`-75.6%`), `0.325` burstiness, `0.848` `MATTR-50` (generalized cleanly).
- **`Qwen3-8B` `dpo_286_combined`:** Passed `Reasoning-50` (`46/50 (-1)`) and cut clichés (`1.876`), **but collapsed `MATTR-50` (`0.863 -> 0.722`)** by repeating core noun phrases (*"Tobacco control expenditures... cigarette sales... tobacco taxes..."*).
- **`Mistral-7B-Instruct-v0.3` `kv_high_burstiness`:** Clichés **rose** (`7.228 -> 8.802`), burstiness stayed flat (`0.334 -> 0.342`), and **`Reasoning-50` crashed `-7/50` (`28/50 -> 21/50`)**.
- **`Mistral-7B-Instruct-v0.3` `dpo_286_combined`:** **`Reasoning-50` collapsed `-17/50` (`28/50 -> 11/50`)** and `MATTR-50` dropped to `0.726` with fragmented `"Title: ..."` academic headers (`0.525` burstiness, `0.091` clichés). Note: Stage 4 reused `Qwen3-4B` rejected pairs, making `Mistral-7B` DPO off-policy.

### Decision
Do not claim universal cross-family generalization. Contextual steering (`kv_high_burstiness`) generalized across `Qwen3-4B -> Qwen3-8B` (`<= 1/50` reasoning loss), failed completely on `Mistral-7B-Instruct-v0.3`, and `dpo_286_combined` introduced severe lexical repetition (`MATTR ~0.72`) on both models. Proceed to Stage 5 blind human evaluation on `Qwen3-8B` (`matched_baseline` vs. `kv_high_burstiness`).

## FN-06: Stage 5 Blind Human Gate (`Qwen3-8B`) Goodhart Split & Single-Rater Fatigue Limit
**Experiment:** `v0.3.0` Stage 5, `30` blind randomized A/B pairs (`Qwen/Qwen3-8B`, seed `42`, `matched_baseline` vs. `kv_high_burstiness`, ~175 words each = `60` passages) scored by a single blind rater (the author, Prasiddha; [v03_stage5_human_ratings.json](../../reports/v03_stage5_human_ratings.json), [v03_stage5_human_summary.json](../../reports/v03_stage5_human_summary.json)).

### Result
- **Initial blind pass (primary preregistered analysis):** Naturalness `10/22` (`45.45%`, `8` ties, `FAIL`), Specificity `8/22` (`36.36%`, `8` ties, `FAIL`), Sentence Flow `13/21` (`61.90%`, `9` ties, `FAIL`).
- **Post-unblinding 1-pair correction (`plos_0019`, protocol deviation):** During a single-sitting `30 x 2` review, the author caught an accidental wrong-option selection on trial `plos_0019` after unblinding and updated it (Flow `Baseline -> Tie`, Naturalness `Baseline -> Intervention`). Post-correction tallies: Naturalness `11/22` (`50.00%`, Wilson CI `[30.7%, 69.3%]`, `p = 1.0`, `FAIL`), Specificity `9/22` (`40.91%`, `[23.3%, 61.3%]`, `FAIL`), Sentence Flow `13/20` (`65.00%`, `[43.3%, 81.9%]`, exact two-sided binomial `p = 0.26`, not distinguishable from `50%` at `n=1`).
- **Metric vs. human split (e.g. `plos_0004`):** Automated counters scored `kv_high_burstiness` at `0.0` clichés and `0.75` burstiness, yet the blind rater rejected it on all 3 dimensions because it echoed the paper title and produced choppy slogan sentences.

### Human & Methodology Limitations
- **Single-rater sample ($n=1$ author rating blind, $N=30$):** Wide Wilson 95% CIs (`[30.7%, 69.3%]`) and potential author bias; neither Flow nor Naturalness is statistically distinguishable from `50%`.
- **Cognitive fatigue flaw (post-hoc split, not preregistered):** Asking one rater to read `60` ~175-word passages in a single sitting degraded late-trial discrimination: in the committed ratings, Trials 1-20 had `66.7%` Naturalness (`10-5`, `5` ties) and `20%` Flow ties (`4/20`), whereas Trials 21-30 dropped to `14.3%` Naturalness (`1-6`, `3` ties) and `60%` Flow ties (`6/10`). Future human evals should cap blocks at `10-15` pairs per sitting across multiple independent raters.

### Decision
Lock Stage 5 as an honest preregistered **primary endpoint FAIL** based on the initial blind pass: Naturalness `45.5%` (`10/22`, `FAIL`), and Sentence Flow `61.9%` initial (`13/21`, `FAIL`; `65.0%` after one post-unblinding correction, `p = 0.26`, not significant). Surface stylometry gains did not translate into an overall human naturalness win over `matched_baseline`.

## FN-07: Single 200-Step GRPO LoRA Run Raised Strict `pass@1` via Format Learning, Not Reasoning; Diversity Effect Untested
**Experiment:** `v0.4.0` Phase 2 diagnostic, `Qwen/Qwen3-1.7B-Base` (LoRA, `200` steps / `1,600` completions, `lr=5e-6`, `beta=0.04`, `seed=42`, Colab `L4`) evaluated on `GSM8K-40` (`####` stripped for diversity) and `30` `modern_cc` prose prompts ([v040_repro_summary.json](../../reports/v040_homogenization/v040_repro_summary.json)).

### Result
- **Surface 1 (`GSM8K-40`, `n=40`):** Strict `pass@1` rose `0.270 -> 0.482` (`+21.2` pts) and `####` format compliance rose `35.0% -> 63.4%` (`truncated_fraction 0.290 -> 0.233`), while `pass@1 / format` stayed flat across all 5 checkpoints (`0.771, 0.784, 0.764, 0.763, 0.761`). `pass@20` moved `0.875 -> 0.900` (`1` item = `0.025`). Clean pairwise cosine stayed flat (`0.8850 -> 0.8859`). Opening-bigram entropy fell at every checkpoint (`1.79 -> 1.65 nats`); no CI possible from the archived summary.
- **Surface 2 (`30` prose prompts):** Clean pairwise cosine stayed flat (`0.6862 -> 0.6903`) and opening-bigram entropy stayed flat (`2.76 -> 2.75 nats`).

### Interpretation & Archival Boundary
- Almost all of the strict `pass@1` gain came from learning to emit the `#### <num>` suffix rather than solving new math problems (conditional accuracy given format did not rise).
- Because this was one small-scale LoRA run (`200` steps, `seed=42`) and raw completions plus `grpo_train_log` were not archived (summary JSON only), this diagnostic does not test whether larger-scale RL causes or avoids homogenization in general.

### Decision
Report Phase 2 strictly as a small-scale format-learning diagnostic. Do not claim GRPO improved math reasoning or settled whether RL causes homogenization.

## FN-08: Format-Free GRPO (`v0.4.1`) Collapsed Answer Openings, Varied Format Adoption by Seed (`23-74%`), and Degraded Coin-Flip Control on GSM-Symbolic (`-3.08` pts)
**Experiment:** `v0.4.1` preregistered 4-run A100 study (`Qwen/Qwen3-1.7B-Base`, LoRA `r=16`, `lr=5e-5`, `beta=0.01`, `16` prompts x `8` rollouts/step x `200` steps = `25,600` completions/run, filtered train set `3,995 / 7,473`, `locked_git_commit = 9875fc0`; [v041_repro_summary.json](../../reports/v041_grpo/main_runs/v041_repro_summary.json)).

### Secondary Findings & Failure Signals
- **Opening-template collapse (not `####`-driven):** Real reward cut answer-opening entropy (`openH 1.4027 -> 0.5706-0.9491 nats`) and raised clean cosine (`0.8824 -> 0.9090-0.9224`) while `starts_####` fell from `4.20%` to `<= 0.10%`. Top single opening bigram jumped from `24-27%` (`"step 1"` at step 0 and coin flip) to `38-68%` (`"let's break"` `43.7%` on seed 42 and `67.6%` on seed 2026; `"to solve"` `38.1%` on seed 1337).
- **Format drift under format-free reward:** Strict `####` format adoption varied by seed (`22.8% / 33.3% / 73.8%`) despite identical reward and nearly identical lenient accuracy (`82.1-82.6%`).
- **Coin-flip control degradation (`n=1`):** Random reward finished `-1.20` pts on GSM8K-500 (`[-2.50, +0.15]`, after a transient `step_050` bump to `0.7435`) and **`-3.08` pts on GSM-Symbolic (`[-4.92, -1.20]`, CI excludes zero)**.
- **Truncation & saturation:** GSM-Symbolic truncation exceeded `5%` on 2 real seeds (`5.42%`, `6.43%`), so non-truncated accuracy is reported alongside all-item accuracy (`0.7962 / 0.8159 / 0.8036` vs. `0.6753` step 0 and `0.6526` coin flip). `frac_reward_zero_std` reached `0.5375-0.6750` on real runs by step 200, indicating most groups carried zero gradient by the end of training on the filtered set.

### Boundaries
- Single-model, single-task (`Qwen3-1.7B-Base`, math word problems), `n=1` coin-flip control seed.
- Opening-bigram concentration measures reduced diversity of answer openings, not reasoning diversity.
- `pass@64` on the separate `100`-problem x `64` subset shifted `1.000 -> 0.990` (`1` problem of `100`), with real runs above step 0 across `k=1..32`.
