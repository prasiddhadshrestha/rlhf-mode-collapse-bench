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
- **`GSM8K-50` (greedy):** `0.940 [0.940, 0.940]` (`47/50`) vs. `0.960 [0.960, 0.960]` (`48/50`) baseline and KV

### Interpretation
`context_prompting_kv` cut clichés by `63.1%` with non-overlapping CIs and zero `GSM8K` loss, whereas `70/30` QLoRA DPO on `50` pairs barely moved clichés (overlapping CIs), left burstiness flat, and lost 1 `GSM8K` item. Two likely causes: formal PLOS academic abstracts lack strong sentence-cadence contrast, and `50` pairs over `2` epochs saturated (`train_loss=0.0511`) without shifting underlying prose rhythm.

## FN-04: Combined Entropy + Cliché DPO-286 (`dpo_286_combined`) Tripped the `-3/50` Reasoning Guardrail
**Experiment:** `v0.3.0` Stage 3B, `Qwen/Qwen3-4B`, Colab `A100`, `286` pairs (`200` audited style + `86` replay), `30` eval prompts x `3` seeds, greedy `GSM8K-50` ([v03_stage3_dpo_ablation_results.json](../../reports/v03_stage3_dpo_ablation_results.json)).

### Result
- **`dpo_286_standard`:** `46/50 (-1)`, `11.240 [9.681, 12.755]` clichés/1k, `0.234 [0.221, 0.248]` burstiness (scaling `50 -> 286` did not improve style).
- **`dpo_286_entropy_only` (`lambda_ent=0.15`):** `45/50 (-2)`, `11.259` clichés/1k, `0.273` burstiness.
- **`dpo_286_cliche_only` (`lambda_cliche=0.50`):** `46/50 (-1)`, `10.255` clichés/1k, `0.232` burstiness.
- **`dpo_286_combined` (`0.15 / 0.50`):** Cut clichés by **`46.7%`** (`12.456 -> 6.639 [5.519, 7.892]`) and lifted burstiness (`0.234 -> 0.292 [0.271, 0.311]`), **but dropped `GSM8K-50` from `47/50 -> 44/50` (`delta = -3`)**, crossing our preregistered `<= 2/50` guardrail.

### Decision
Log as unacceptable reasoning degradation on `Qwen3-4B` under the preregistered contract; carry `dpo_286_combined` forward to Stage 4 (`Qwen3-8B` and `Mistral-7B-Instruct-v0.3`) strictly to test whether larger/other models absorb the combined regularizer without crossing `-3/50`.

## FN-05: Zero Generalization to `Mistral-7B-Instruct-v0.3` & `MATTR-50` Repetition Collapse
**Experiment:** `v0.3.0` Stage 4, `Qwen/Qwen3-8B` and `mistralai/Mistral-7B-Instruct-v0.3`, Colab `L4`, `30` prompts x `3` seeds, greedy `GSM8K-50` ([v03_stage4_generalization_results.json](../../reports/v03_stage4_generalization_results.json), [v03_stage4_raw_outputs.jsonl](../../reports/v03_stage4_raw_outputs.jsonl)).

### Result
- **`Qwen3-8B` `kv_high_burstiness`:** `46/50 (-1)`, `2.629` clichés/1k (`-75.6%`), `0.325` burstiness, `0.848` `MATTR-50` (generalized cleanly).
- **`Qwen3-8B` `dpo_286_combined`:** Passed `GSM8K-50` (`46/50 (-1)`) and cut clichés (`1.876`), **but collapsed `MATTR-50` (`0.863 -> 0.722`)** by repeating core noun phrases (*"Tobacco control expenditures... cigarette sales... tobacco taxes..."*).
- **`Mistral-7B-Instruct-v0.3` `kv_high_burstiness`:** Clichés **rose** (`7.228 -> 8.802`), burstiness stayed flat (`0.334 -> 0.342`), and **`GSM8K-50` crashed `-7/50` (`28/50 -> 21/50`)**.
- **`Mistral-7B-Instruct-v0.3` `dpo_286_combined`:** **`GSM8K-50` collapsed `-17/50` (`28/50 -> 11/50`)** and `MATTR-50` dropped to `0.726` with fragmented `"Title: ..."` academic headers (`0.525` burstiness, `0.091` clichés). Note: Stage 4 reused `Qwen3-4B` rejected pairs, making `Mistral-7B` DPO off-policy.

### Decision
Do not claim universal cross-family generalization. Contextual steering (`kv_high_burstiness`) generalized across `Qwen3-4B -> Qwen3-8B` (`<= 1/50` reasoning loss), failed completely on `Mistral-7B-Instruct-v0.3`, and `dpo_286_combined` introduced severe lexical repetition (`MATTR ~0.72`) on both models. Proceed to Stage 5 blind human evaluation on `Qwen3-8B` (`matched_baseline` vs. `kv_high_burstiness`).
