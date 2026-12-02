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
