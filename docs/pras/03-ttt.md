# 03: Gentle Test-Time Practice (`src/stylebench/train/ttt.py`)

**Scope:** Gentle Test-Time Training (`1-3` steps @ `5e-5`) to test adaptation vs. cramming

## Mental Model
Temporary muscle memory: before answering, the model saves a backup of a few internal weights, does a quick practice run on real human paragraphs, writes the answer, and restores the backup.

## What Broke in `v0.1.0` -> `v0.2.0` Fix
- `v0.1.0` ran `8` heavy practice rounds (`1.5e-4`), causing the model to cram and memorize the sample text (`loss 3.74 -> 0.0855`) and lose math accuracy (`8/8 -> 6/8`).
- `v0.2.0` (`gentle_ttt_sweep_configs`) tests `1`, `2`, and `3` light passes at `5e-5` to see if a small nudge restores natural writing without cramming.
