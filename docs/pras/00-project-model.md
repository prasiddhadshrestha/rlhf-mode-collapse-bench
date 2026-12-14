# 00: Project Mental Model (`rlhf-mode-collapse-bench`)

**Status:** `v0.3.1` (Stages 1-5 complete across Qwen3-4B, Qwen3-8B, Mistral-7B, and blind human evaluation)

## Core Question
When RLHF narrows a model's writing style, can we recover natural style diversity **without** destroying reasoning IQ (`GSM8K`)?

## 4-Tier Memory Ladder
1. **Decoding physics (`probe/decoding.py`):** Temperature / `Min-P` / repetition penalty (cheapest, no weight change).
2. **Context prompting (`KV`):** In-context style examples (worked best in `v0.1.0` without hurting IQ).
3. **Fast weights (`train/ttt.py`):** Gentle In-Place Test-Time Training (`1–3` steps @ `5e-5`) — testing whether lower steps/LR fixes `v0.1.0` 8-step overfitting.
4. **Slow weights (`train/dpo.py` + `train/replay.py`):** `70/30` style/reasoning-replay QLoRA DPO.
