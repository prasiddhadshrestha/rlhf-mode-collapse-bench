# `rlhf-mode-collapse-bench` `v0.3.0` Technical Roadmap & Experiment Design

*Self-contained planning packet built from the verified `v0.2.0` baseline (`06d6207`, tag `v0.2.0`), `docs/pras/failure-nodes.md` (`FN-01`–`FN-03`), `PRAS.md`, and `A100` compute availability (`~590` Colab Pro units).*

---

## 1. Exact Starting State (`v0.2.0` Verified Baseline)

Under the matched `v0.2.0` protocol (`Qwen/Qwen3-4B`, `T4`, `3` seeds `42, 1337, 2026`, `ESSAY_SYS`, `temp=0.75`, `15` pre-Nov-2022 `CC-BY-4.0` PLOS prompts, greedy `GSM8K-50` + `REASON_SYS`):

| Condition | `cv_burstiness` | `cliche_per_1k` | `mattr_50` | `gsm8k_50_acc` | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rlhf_baseline_matched` | `0.235 [0.213, 0.263]` | `13.830 [11.536, 16.071]` | `0.869 [0.865, 0.874]` | `0.960 [0.960, 0.960]` | `reports/v02_colab_baseline_matched.json` |
| **`context_prompting_kv`** | **`0.263 [0.254, 0.276]`** | **`5.098 [4.467, 5.566]`** | `0.863 [0.861, 0.864]` | **`0.960 [0.960, 0.960]`** | `reports/v02_colab_kv_dpo_results.json` |
| `dpo_70_30_replay` (`n=50`) | `0.237 [0.227, 0.252]` | `12.121 [10.888, 13.711]` | `0.860 [0.851, 0.867]` | `0.940 [0.940, 0.940]` | `reports/v02_colab_kv_dpo_results.json` |

Separate `v0.2.0` `In-Place-TTT` sweep (`no system prompt`, `temp=0.8`, sampled `GSM8K-50`, `reports/v02_colab_t4_results.json`):
- `gentle_ttt_1..3step` (`5e-5`) stayed flat on style (`0.278-0.287` burstiness, `10.057-10.853` clichés/1k vs. `9.340` baseline) and nudged `GSM8K-50` down (`0.567 -> 0.540`).

### Unanswered Questions Inherited by `v0.3.0`
1. **Why did `DPO` underperform `KV`?** Was it because weight adaptation fails here, or simply because `n=50` pairs (`35` style / `15` replay) saturated immediately (`train_loss=0.0511`)?
2. **Can an explicit diversity/entropy loss cure DPO margin collapse?** (Manush feedback: add an explicit token-entropy / style-deviation penalty into DPO loss.)
3. **Does `KV` generalize across scale & model families?** (`Qwen3-4B` -> `Qwen3-8B` -> `Mistral-7B-Instruct-v0.3`.)
4. **How sensitive is `KV` to the exemplars in context?** (`PLOS` academic abstracts vs. high-burstiness human prose.)
5. **Does cutting clichés actually improve human-perceived naturalness?** (Regex metrics alone cannot prove prose reads better.)

---

## 2. The 5 Pillars of `v0.3.0` (Level 3 -> Level 4 Upgrade)

### Pillar 1: Custom Entropy- & Cliché-Regularized DPO Loss (`Manush` Loss Idea)
In `v0.2.0`, standard `DPO + RPO` (`beta=0.1`, `rpo_alpha=0.25`) drove training loss near `0.000` by step 15 while barely moving clichés (`13.830 -> 12.121`).

**Proposed `v0.3.0` Objective (`train/dpo.py` subclass of `trl.DPOTrainer`):**
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DPO+RPO}} + \lambda_{\text{ent}} \cdot \max\bigl(0,\; H_{\text{target}} - \bar{H}_{\theta}(\text{chosen})\bigr) + \lambda_{\text{cliche}} \cdot \bar{P}_{\theta}(\text{cliché BPE tokens})$$

- **Entropy-floor hinge (`lambda_ent * max(0, H_target - H_policy)`):** Penalizes the policy only when mean next-token Shannon entropy drops below a target floor `H_target` (calibrated from the baseline/reference distribution), preventing distribution sharpening without forcing incoherent randomness.
- **Cliché probability penalty (`lambda_cliche * P_cliche`):** Uses the existing inflection-aware cliché BPE token ID set from `probe/decoding.py` (`min_alpha_chars >= 4`) to directly penalize probability mass assigned to cliché stems during preference optimization.
- **Controlled Ablation:** Run **`Standard DPO-286`** (`lambda_ent=0, lambda_cliche=0`) side-by-side against **`Regularized DPO-286`** (`lambda_ent > 0, lambda_cliche > 0`) on the exact same `286` pairs so the loss term's causal effect is isolated cleanly.

### Pillar 2: Scale `70/30` DPO From `50` Pairs -> `286` Pairs
- `data/public/train_modern_cc_disjoint.jsonl` already contains **`300`** pre-Nov-2022 `CC-BY-4.0` passages.
- **Action:** Reserve `train_recs[0:4]` for `KV` exemplars, use **`200`** disjoint passages (`train_recs[4:204]`) for `build_on_policy_dpo_pairs`, and mix with **`86`** disjoint replay pairs from `build_reasoning_replay_pairs(count=86)` via `mix_style_and_reasoning_pairs(..., style_ratio=0.70, total_pairs=286)`.
- **Eval Power:** Evaluate across **all `30` prompts** in `data/public/modern_cc_2015_2022.jsonl` (2x `v0.2.0`'s `15` prompts) + **`50` `GSM8K`** across `3` seeds (`42, 1337, 2026`).

### Pillar 3: Cross-Scale & Cross-Family Matrix (`A100`)
Test the matched 4-condition ladder (`baseline_matched`, `context_prompting_kv`, `dpo_286_standard`, `dpo_286_entropy_reg`) on:
1. **`Qwen/Qwen3-4B`** (anchor to `v0.2.0` on `30` prompts)
2. **`Qwen/Qwen3-8B`** (2x scale, ungated on HF, native `bf16` on `A100`, notebook already scaffolded in `notebooks/v03_a100_qwen3_8b_sweep.ipynb`)
3. **`mistralai/Mistral-7B-Instruct-v0.3`** (independent architecture, tokenizer, and RLHF pipeline; ungated on HF)

**Required Code Fix Before Running Non-Qwen3 Models:**
- `dpo.py` line 101 and notebook helpers currently pass `enable_thinking=False` unconditionally to `tokenizer.apply_chat_template(...)`.
- Add a small helper `_format_chat(tokenizer, messages)` that inspects `inspect.signature` / template behavior or catches `TypeError` / model-family check so `Mistral-7B-Instruct-v0.3` works cleanly without breaking `Qwen3-*`.

### Pillar 4: `KV` Exemplar Sensitivity Ablation
Compare three `KV` system prompts under identical decoding on `Qwen3-8B` & `Mistral-7B`:
- **`kv_plos`:** 2 formal `PLOS ONE` `CC-BY-4.0` excerpts (`train_recs[0], train_recs[2]`)
- **`kv_high_burstiness`:** 2 varied-cadence human essay excerpts (`human_public_domain.jsonl`)
- **`kv_random_control`:** 2 shuffled/off-style control excerpts

**What this answers:** Whether `v0.2.0`'s `0.263` burstiness ceiling happened because `PLOS` abstracts are naturally uniform academic prose, or because `KV` prompting itself hits a burstiness limit.

### Pillar 5: Blind Pairwise Naturalness Judge (`Qwen3-14B` on `A100`)
- Use a frozen larger judge model (`Qwen/Qwen3-14B` in 4-bit/bf16 on `A100`) to score `30` essay pairs (`baseline` vs. `kv_plos`, `kv_plos` vs. `dpo_286_entropy_reg`) across 3 dimensions: **Naturalness**, **Specificity**, and **Sentence Flow**.
- **Bias Controls:** Strip model/tier labels, randomize `(A, B)` order and run **both `(A, B)` and `(B, A)` swaps** per pair, recording win / tie / position-consistent win rate.

---

## 3. Execution Plan & `A100` Compute Budget (~590 Units Available)

| Phase | Scope | Hardware & Est. Time | Est. Units |
| :--- | :--- | :--- | :--- |
| **Phase 0 (Ready Now)** | Run existing `notebooks/v03_a100_qwen3_8b_sweep.ipynb` (`Qwen3-8B`, `30` prompts, `50`-pair DPO) | Colab `A100` (`~15 min`) | `~4-5` |
| **Phase 1 (CPU Code + Tests)** | Implement `_format_chat()` portability, `RegularizedDPOTrainer` (Manush entropy/cliché loss), `286`-pair mixer support, and `pytest` unit tests (`ruff check .` green) | Local CPU + CI | `0` |
| **Phase 2 (Main `A100` Matrix)** | Run `Qwen3-4B`, `Qwen3-8B`, and `Mistral-7B-Instruct-v0.3` across `baseline`, `kv_plos`, `kv_high_burstiness`, `dpo_286_standard`, `dpo_286_entropy_reg` | Colab `A100` (`~2-2.5 hrs` total) | `~30-40` |
| **Phase 3 (Blind Judge)** | Run order-swapped `Qwen3-14B` pairwise judge over archived `Phase 2` essay JSONLs | Colab `A100` (`~30 min`) | `~7-8` |

Total estimated `A100` spend: **`~45-55` units** out of `~590` (`<10%` of remaining budget).

---

## 4. Non-Negotiable Engineering & Experimental Rules
1. **Strict Matched Protocol:** Every tier in a comparison table MUST use the exact same `ESSAY_SYS`, sampling parameters (`temp=0.75, top_p=0.92, max_new_tokens=260`), and greedy `GSM8K-50` (`REASON_SYS`, `do_sample=False`, `max_new_tokens=128`). Never mix sampled vs. greedy `GSM8K` in one table.
2. **Intervention vs. Measurement:** Report `cv_burstiness`, `cliche_per_1k`, `mattr_50`, `gsm8k_50_acc`, and judge win-rates separately. Never collapse them into a vague claim that "style improved."
3. **CI Discipline:** Always run `uv run ruff check .` (including `notebooks/`) and `uv run pytest -v` locally before pushing.
4. **Honest Failure Logging:** Any failed hypothesis (e.g., if `Regularized DPO-286` still loses to `KV` or hurts `GSM8K`) goes straight into `docs/pras/failure-nodes.md` as `FN-04+`.
