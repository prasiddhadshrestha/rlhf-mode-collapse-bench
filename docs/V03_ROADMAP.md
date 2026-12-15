# `rlhf-mode-collapse-bench` `v0.3.0` Technical Roadmap & Experimental Contract

*Updated from the `v0.2.0` baseline (`06d6207`, tag `v0.2.0`) and methodological audit. Neither contextual steering (`KV`) nor weight-based adaptation (`DPO`) is assumed to win.*
*(Historical naming note: the 50-item synthetic reasoning suite referred to as `GSM8K-50` in this frozen contract was renamed `Reasoning-50` in current prose.)*

---

## 1. Central Research Question (`Option C`)

> **When does contextual steering outperform weight-based adaptation in recovering stylistic diversity from instruction-tuned language models without degrading reasoning performance?**

### Competing Tracks
- **Track A (Contextual Steering, zero weight updates):** `kv_plos`, `kv_high_burstiness`, `kv_random_control` (multiple exemplar sets per category).
- **Track B (Weight-Based Adaptation, persistent LoRA updates):** `dpo_50` (reproduced under `v0.3.0` protocol), `dpo_286_standard`, `dpo_286_entropy_only`, `dpo_286_cliche_only`, `dpo_286_combined`.

### Multidimensional Success Criteria (Never Collapse Into One Score)
| Dimension | Target Direction | Notes |
| :--- | :--- | :--- |
| `cliche_per_1k` | Lower | Relative delta vs. each model's own baseline |
| `cv_burstiness` | Meaningful lift without incoherence | Not maximization at the expense of readability |
| `mattr_50` | No material degradation | Tracked separately from burstiness and clichés |
| `gsm8k_50_acc` | No material degradation | Report raw `k/50` + question-level bootstrap CI |
| Human blind A/B (`n=30`) | Higher preference | Scored separately on Naturalness, Specificity, Flow |
| Operational cost | Lower is better | Track training time/VRAM *and* `KV` extra prompt tokens/latency |

*(Note: `KV` has zero additional model-weight training cost, NOT zero operational cost — it still consumes extra context tokens, KV cache memory, and inference latency.)*

---

## 2. Verified `v0.2.0` Starting State

Under `v0.2.0` (`Qwen/Qwen3-4B`, `T4`, `3` seeds, `ESSAY_SYS`, `temp=0.75`, `15` PLOS prompts, greedy `GSM8K-50` + `REASON_SYS`):
- `rlhf_baseline_matched`: `cv_burstiness=0.235`, `cliche_per_1k=13.830`, `mattr_50=0.869`, `gsm8k_50_acc=48/50 (0.960)`
- `context_prompting_kv`: `cv_burstiness=0.263`, `cliche_per_1k=5.098` (`-63.1%`), `mattr_50=0.863`, `gsm8k_50_acc=48/50 (0.960)`
- `dpo_70_30_replay` (`n=50`): `cv_burstiness=0.237`, `cliche_per_1k=12.121`, `mattr_50=0.860`, `gsm8k_50_acc=47/50 (0.940)` (`FN-03`)
- Separate `In-Place-TTT` sweep (`no system prompt`, `temp=0.8`, sampled `GSM8K`): `gentle_ttt_1..3step` stayed flat (`0.278-0.287` burstiness, `10.057-10.853` clichés) and dipped `GSM8K-50` (`0.567 -> 0.540`) (`FN-02`).

---

## 3. Methodological Fixes Required Before GPU Runs

### Fix A: Statistical Unit & Deterministic `GSM8K` Audit
- **Problem caught:** `do_sample=False` on `GSM8K-50` is deterministic across random seeds, so 3 generation seeds yield identical `48/50` scores (`[0.960, 0.960]`) rather than 3 independent observations.
- **Fix:**
  1. Report raw counts (`48/50`, `47/50`) alongside percentages.
  2. Bootstrap over **evaluation questions** (`n=50`) and **paired prompt outcomes** rather than 3 identical seed runs.
  3. Distinguish **training seeds** from **generation seeds**, and account for repeated generations on the same `30` prompts.
  4. Never treat overlapping confidence intervals as a formal significance test, and never call a `1-2` point difference a crossover without uncertainty support.

### Fix B: Explicit DPO 4-Condition Ablation & Pair Quality Audit
We isolate data scale (`50 -> 286` pairs) separately from loss regularization (`external reviewer` entropy/cliché feedback) using a strict 4-condition ablation on identical `286` pairs (`200` style + `86` reasoning replay, plus reproducing `dpo_50` under the `30`-prompt `v0.3.0` protocol):

| Condition | Entropy Hinge (`lambda_ent`) | Cliché Penalty (`lambda_cliche`) | What It Isolates |
| :--- | :--- | :--- | :--- |
| `dpo_286_standard` | Off | Off | Pure `50 -> 286` dataset scale delta (vs. `dpo_50`) |
| `dpo_286_entropy_only` | On | Off | Entropy floor (`max(0, H_target - H_policy)`) alone |
| `dpo_286_cliche_only` | Off | On | Cliché BPE penalty alone |
| `dpo_286_combined` | On | On | Interaction between both regularizers |

**Important Loss Caveats (Treat as Experimental Hypotheses, Not Proven Fixes):**
- Higher next-token entropy is not automatically stylistic diversity (a model can become less certain on factual/reasoning tokens without improving prose flow).
- Single-token cliché penalties can punish natural uses of words like `"important"` and miss multi-token BPE phrases.
- **Mandatory Pre-Training Pair Audit:** Manually inspect `30` random pairs from the `286`-pair set before training to verify chosen responses are genuinely better, rejected responses are meaningfully worse on the same task, and reasoning replay pairs actually protect reasoning (`70/30` is a design choice, not a proven optimum).

### Fix C: Multiple Exemplar Sets for `KV` & Length-Matched Controls
- Two fixed excerpts test the personality of two passages, not an exemplar category.
- Use **multiple distinct exemplar sets** within each category (`kv_plos`, `kv_high_burstiness`, `kv_random_control`), matched in character/token length so the random control is a fair comparison.

### Fix D: Explicit Chat-Template Compatibility & Per-Model Baselines
- Do **not** use `inspect.signature()` to probe `apply_chat_template` kwargs (methods accepting `**kwargs` pass signature checks yet fail inside Jinja2 templates). Use an explicit model-family compatibility helper tested on both `Qwen3` and `Mistral-7B-Instruct-v0.3`.
- Compare every intervention **only against its own model's baseline** — never compare raw cliché scores across `Qwen3` and `Mistral`.

### Fix E: Human Blind Eval Primary, `Qwen3-14B` Judge Secondary
- **Primary:** `30` blind, order-randomized pairwise human evaluations scored separately on **Naturalness**, **Specificity**, and **Sentence Flow**.
- **Secondary:** Order-swapped `Qwen/Qwen3-14B` judge where `(A, B)` and `(B, A)` swaps are aggregated into **one paired observation** (consistent win / tie / position-inconsistent), not two independent samples.

---

## 4. Staged Execution Order (Freeze Contract First)

| Stage | Scope | Gate to Advance |
| :--- | :--- | :--- |
| **Stage 1: Freeze Experimental Contract** *(CPU)* | Lock `30` eval prompts, verify SHA-256 disjointness, manually audit `30` DPO pairs, fix question-level bootstrap CIs, write explicit chat-template helper + tests (`ruff check .`, `pytest`), reproduce `dpo_50` baseline under `v0.3.0` protocol. | **Split Verdict:** Complete for **Stage 2 (`KV`)**; **Stage 3 (`DPO`)** remains conditional on manually auditing on-policy `rejected` style completions generated in Stage 3. |
| **Stage 2: Contextual Steering (`KV`)** *(`A100`)* | On `Qwen3-8B`: `baseline`, `kv_plos`, `kv_high_burstiness`, `kv_random_control` using multiple exemplar sets per category across `30` prompts + `GSM8K-50`. | Identifies whether `KV` works via example presence, cadence, or specific excerpts. |
| **Stage 3: Weight Adaptation (`DPO`)** *(`A100`)* | On `Qwen3-4B`: `dpo_286_standard`, `dpo_286_entropy_only`, `dpo_286_cliche_only`, `dpo_286_combined` (after verifying gradient behavior of custom regularizers). | Isolates scale (`50 -> 286`) and each regularizer cleanly. |
| **Stage 4: Generalization** *(`A100`)* | Take only the strongest `KV` variant and strongest `DPO` variant from Stages 2-3 and test against own baselines on `Qwen3-8B` and `Mistral-7B-Instruct-v0.3`. | Avoids running noisy full-matrix sweeps before earlier stages justify them. |
| **Stage 5: Blind Human + Judge Eval** | `30` blind human pairwise comparisons + paired `Qwen3-14B` order-swapped judge across Naturalness, Specificity, and Flow. | Confirms whether metric gains match actual reading quality. |

*(Scope Note: Because Stage 2 explores `KV` on `Qwen3-8B` and Stage 3 explores `DPO` on `Qwen3-4B`, only Stage 4 supports direct head-to-head "outperformed under matched conditions" claims. Passing `41+` `pytest` and `ruff check .` establishes software hygiene, not experimental validity.)*

---

## 5. Preregistered Decision Thresholds & Metric Hierarchy

*These thresholds are frozen before running Stage 2 and must not be altered after observing experimental outcomes.*

### 1. Primary Human Evaluation: Naturalness
- **Primary endpoint:** Overall human preference for naturalness.
- **Secondary endpoints:** Specificity and sentence flow.
- **Sample:** `30` blind, independently judged response pairs.
- Each judgment is classified as `intervention win`, `baseline win`, or `tie`.
- **Primary preference rate:** `intervention wins / (intervention wins + baseline wins)`.
- Require at least `20` decisive comparisons (non-ties) for the primary endpoint to be interpretable.
- **Minimum meaningful improvement:** `>= 65%` intervention preference among decisive comparisons.
- Report raw `win/loss/tie` counts, preference rate, and uncertainty. Ties are reported separately and never silently discarded.
- Crossing `65%` is evidence of a practically meaningful preference signal, not proof of universal superiority.

### 2. Reasoning Preservation: `GSM8K-50`
- Compare each intervention against its own model's baseline using the exact same `50` questions, prompts, decoding settings, and scoring procedure.
- Report raw correct counts (`k/50`) and question-level paired differences.
- **Maximum acceptable point-estimate degradation:** `2` questions out of `50` (`4` percentage points).
- A decline of `3` or more questions out of `50` is classified as unacceptable reasoning degradation.
- Remaining within this `0 to -2 / 50` tolerance does not establish statistical equivalence or general reasoning preservation.

### 3. Explicit Metric Hierarchy (If Automated Clichés & Human Preference Diverge)
- **Human preference for naturalness + reasoning guardrail (`<= 2/50` drop) outranks automated stylometric proxies.**
- If an intervention passes the `GSM8K-50` guardrail and achieves `>= 65%` decisive human preference for naturalness while `cliche_per_1k` worsens, it is **classified as a human-naturalness winner** AND **triggers a diagnostic audit of why the cliché lexicon diverged from human judgment** (reported transparently as a mixed metric outcome, never spun as an across-the-board win).
