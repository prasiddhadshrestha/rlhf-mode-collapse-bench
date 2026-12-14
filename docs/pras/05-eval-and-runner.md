# 05: Math IQ Suite & Preflight Runner (`reasoning_eval.py` + `v02_runner.py`)

**Scope:** Extended `50`-item `GSM8K` reasoning suite and CPU preflight runner

## Mental Model
- **`reasoning_eval.py`:** Expands the math retention check from `8–10` items (`v0.1.0`) to **`50` word problems** (`EXTENDED_REASONING_SUITE`) with **`128` tokens** of generation room (`RECOMMENDED_MAX_NEW_TOKENS`) so answers don't get truncated mid-step.
- **`v02_runner.py`:** CPU preflight checker that verifies the `2005–2022` prose splits pass `corpus.py`, train/eval are disjoint, and the `3`-seed + `1–3` light TTT + `35/15` DPO plan is valid before touching Colab GPUs.
