# 00: Project Mental Model (`rlhf-mode-collapse-bench`)

**Status:** `PARTIAL` (`v0.2.0` CPU scaffolding merged at `7430d15`; GPU sweeps & module audits pending)

## Core Question
When RLHF narrows a model's writing style, can we recover natural style diversity **without** destroying reasoning IQ (`GSM8K`)?

## 4-Tier Memory Ladder
1. **Decoding physics (`probe/decoding.py`):** Temperature / `Min-P` / repetition penalty (cheapest, no weight change).
2. **Context prompting (`KV`):** In-context style examples (worked best in `v0.1.0` without hurting IQ).
3. **Fast weights (`train/ttt.py`):** Gentle In-Place Test-Time Training (`1–3` steps @ `5e-5`) — testing whether lower steps/LR fixes `v0.1.0` 8-step overfitting.
4. **Slow weights (`train/dpo.py` + `train/replay.py`):** `70/30` style/reasoning-replay QLoRA DPO.
