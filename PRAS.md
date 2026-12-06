# PRAS.md: Engineering Ownership Notebook (`rlhf-mode-collapse-bench`)

*This is my working engineering notebook for `rlhf-mode-collapse-bench`: what I understand, what I still need to trace/verify, and what broke or surprised me across `v0.1.0` and `v0.2.0`.*
* **Plain-English Vocabulary Guide:** [docs/pras/vocab.md](docs/pras/vocab.md)
* **2-Minute Plain-English Story (Coffee-Chat / Interview Playbook):** [docs/pras/story.md](docs/pras/story.md)

## Why I Built This
RLHF-tuned models (`Qwen3-4B`) often write cleaner, safer prose than base models while collapsing into repetitive clichés and narrow rhythm (`-33.2%` entropy in `v0.1.0` runs). This benchmark tests **four tiers of fixes** (decoding -> KV prompting -> gentle In-Place-TTT -> 70/30 reasoning-replay DPO) without sacrificing reasoning accuracy (`GSM8K`).

---

## Mental Model: RLHF

A language model initially learns to predict text. This gives it the ability to generate many kinds of responses, but does not automatically make it a reliable assistant.

RLHF uses human preference feedback to further train the model toward responses people prefer.

The model is not simply taught a list of approved sentences. It is adjusted so that certain response behaviors become more likely.

### Why it matters to this project

If preference training consistently rewards similar response patterns, the model may increasingly rely on those patterns.

This could improve clarity, helpfulness, and instruction following while also narrowing stylistic variation.

The project investigates whether this tradeoff occurs and whether stylistic diversity can be recovered without degrading reasoning.

### Important distinction

A model producing more generic or repetitive responses after post-training is an observed behavior. Claiming RLHF caused that behavior requires a controlled comparison.

The project must distinguish measured behavior from the causal explanation for that behavior.

---

## Ownership Status Map (`v0.3.0` Honest Audit)

| Module | Status | What I Know / Verified | Notebook Link |
| :--- | :--- | :--- | :--- |
| **System Pipeline** | `PARTIAL` | Understand the 4-tier Memory Ladder (`decoding -> KV -> TTT -> DPO`), `GSM8K-50` IQ gate, and Stage 5 blind human Goodhart finding. | [00-project-model.md](docs/pras/00-project-model.md) |
| `corpus.py` | `UNDERSTOOD` | Verified the 4 bouncer rules (`>=80` words, `2005-2022` window, open license, SHA-256 split-disjointness). | [01-corpus.md](docs/pras/01-corpus.md) |
| `metrics.py` | `PARTIAL` | Know `MATTR-50`, `cv_burstiness`, and cliché rate concepts; haven't audited all edge cases yet. | *(pending trace)* |
| `stats.py` | `UNDERSTOOD` | Understand 3-seed bootstrap `95% CI` and the `n=3` discrete-interval caveat. | [02-stats.md](docs/pras/02-stats.md) |
| `train/ttt.py` | `UNDERSTOOD` | Understand temporary weight backup/restore and why `v0.2.0` cuts practice from `8` heavy steps to `1-3` light steps (`5e-5`). | [03-ttt.md](docs/pras/03-ttt.md) |
| `train/replay.py` & `dpo.py` | `UNDERSTOOD` *(replay mixer)* / `PARTIAL` *(DPO)* | Understand the `70/30` style/math mix and the test-set anti-cheating check. | [04-replay.md](docs/pras/04-replay.md) |
| `train/v03_dpo.py` | `PARTIAL` | `v0.3.0` scaled `286`-pair DPO + entropy/cliché regularizer trainer (`FN-04`, `FN-05`). Pending trace. | [V03_ROADMAP.md](docs/V03_ROADMAP.md) |
| `train/reasoning_eval.py` | `UNDERSTOOD` | Verified `50`-item word-problem IQ suite and `128`-token headroom. | [05-eval-and-runner.md](docs/pras/05-eval-and-runner.md) |
| `v02_runner.py` | `UNDERSTOOD` | Verified CPU preflight checklist wiring corpus, seeds, TTT grid, and `70/30` DPO mix. | [05-eval-and-runner.md](docs/pras/05-eval-and-runner.md) |
| `schemas.py` & `tokenizer.py` | `D1/D2` | Dataclass schemas, BPE token helpers, and config plumbing. | *(plumbing)* |
| `benchmark.py` & `cli.py` | `D1/D2` | Unified benchmark orchestration and CLI entrypoint (`49/49` pytest, `0` ruff). | *(plumbing)* |
| `probe/decoding.py`, `probe/perplexity.py`, `probe/prompts.py`, `probe/runner.py` | `D1/D2` | Decoding physics, perplexity measurement, prompt templates, and probe runner plumbing. | *(plumbing)* |
| `train/runner.py` | `D1/D2` | Training tier execution harness plumbing. | *(plumbing)* |
| `v03_contract.py`, `v03_stage2.py`, `v03_stage5_human.py` | `D1/D2` | `v0.3.0` preregistered contract checks, Stage 2 `Qwen3-8B` KV runner, and Stage 5 blind human eval CLI/scoring plumbing. | *(plumbing)* |
| **Failure Nodes** | `ACTIVE` | Logged `FN-01` to `FN-06` (`Params4bit`, gentle-TTT, `70/30` DPO, `DPO-286` `GSM8K` drop, `Mistral-7B` transfer fail, blind human `50/50` Goodhart). | [failure-nodes.md](docs/pras/failure-nodes.md) |

---

## v0.2.0 GPU Findings: Context Prompting Leads

**Model:** `Qwen/Qwen3-4B`
**Hardware:** Google Colab `T4`
**Seeds:** `3` (`42, 1337, 2026`)

### Matched Protocol

All three interventions were evaluated under the same `ESSAY_SYS` prompt, temperature `0.75`, greedy `GSM8K-50` evaluation, and `15` PLOS prompts.

| Condition | Burstiness | Clichés / 1k | MATTR-50 | GSM8K-50 |
| :--- | :--- | :--- | :--- | :--- |
| RLHF baseline | `0.235` | `13.830` | `0.869` | `96%` |
| Context prompting | `0.263` | `5.098` | `0.863` | `96%` |
| DPO + reasoning replay | `0.237` | `12.121` | `0.860` | `94%` |

### Main Finding

Context prompting reduced measured cliché density by `63.1%` while preserving the baseline `GSM8K-50` score.

Burstiness increased (`0.235 -> 0.263`), while `MATTR-50` declined slightly (`0.869 -> 0.863`). The intervention therefore improved some measured stylistic characteristics, not every dimension of stylistic diversity.

DPO with reasoning replay produced a smaller reduction in cliché density (`13.830 -> 12.121`) and a two-percentage-point decline in observed reasoning accuracy (`96% -> 94%`).

### Failure Nodes

- **v0.1.0 TTT baseline:** Aggressive 8-step TTT (`1.5e-4`) overfit the reference chunk (`PPL 36.94 -> 63.36`).
- **FN-01:** First-pass Colab notebook symbol (`score_document`) and 4-bit `Params4bit` vs. `InPlaceTTTAdapter.adapt()` mismatch.
- **FN-02:** Gentle TTT (`1-3` steps @ `5e-5`) did not meaningfully improve measured style metrics; reasoning accuracy point estimates declined with additional steps.
- **FN-03:** `70/30` DPO with reasoning replay produced limited stylistic improvement and did not fully preserve measured reasoning accuracy.

### Experimental Integrity

The `v0.2.0` TTT sweep used a different evaluation protocol: no system prompt, temperature `0.8`, and sampled `GSM8K` generation (`56.7% -> 54.0%`).

Its scores must not be directly compared with the matched-protocol results.

### Current Interpretation

Context prompting is the strongest intervention tested so far. It changes generation behavior without directly modifying model weights.

The results motivate further investigation into whether contextual stylistic guidance can improve naturalness and writing quality beyond reducing measured cliché frequency.

### Remaining Questions

1. Does the improvement generalize to unseen writing prompts?
2. Does it improve human-perceived naturalness, flow, and specificity?
3. How sensitive are the results to the examples supplied in context?
4. Can the observed improvements be reproduced on another model?

---

## Stage 2 Findings: `Qwen3-8B` Contextual Steering

Across `30` evaluation prompts, `3` generation seeds (`42, 1337, 2026`), and `3` exemplar sets per category (`900` essays archived in `reports/v03_stage2_qwen3_8b_raw_outputs.jsonl`), contextual prompting substantially changed measured stylistic characteristics:

- The shuffled PLOS control (`kv_random_control`, `391.7` prompt tokens) reduced cliché density by `48.9%` (`10.753 -> 5.496 / 1k`) relative to `matched_baseline` (`58.0` tokens), suggesting contextual material itself contributes to the observed effect.
- Exemplar composition produced additional differences: `kv_high_burstiness` (`488.3` prompt tokens) achieved `3.034` clichés/1k (`-71.8%`) and `0.321` burstiness (`+44.6%`), compared with `kv_plos` (`4.843`, `0.268`) and `kv_random_control` (`5.496`, `0.282`).
- `MATTR-50` declined under `kv_high_burstiness` (`0.863 -> 0.843`), which is a measurable lexical-diversity trade-off rather than proof of improved or degraded writing quality.
- **Open Stage 2 gaps before Stage 3:** (1) prompt-token counts differed across categories (`391.7` vs. `423.0` vs. `488.3`), so token-length remains a confound; (2) intervention-specific `GSM8K-50` scores under each KV prompt (`47/50` baseline only so far) and prompt-level paired CIs must be reported before claiming reasoning preservation.

### Stage 2 Gap-Closer (`A100`, `reports/v03_stage2_gap_closer_results.json`)
- **Intervention-Specific `GSM8K-50` (`<= 2/50` guardrail passed across all `9` sets vs. `47/50` baseline):**
  - `kv_plos`: `47/50 (0)`, `47/50 (0)`, `46/50 (-1)`
  - `kv_high_burstiness`: `47/50 (0)`, `46/50 (-1)`, `45/50 (-2)`
  - `kv_random_control`: `47/50 (0)`, `45/50 (-2)`, `46/50 (-1)`
- **Token-Count-Matched (`348.0` vs. `344.0` prompt tokens, `n=30` prompts):**
  - `kv_high_burstiness`: `cliche_per_1k = 2.736 [2.053, 3.610]`, `cv_burstiness = 0.314 [0.293, 0.337]`
  - `kv_random_control`: `cliche_per_1k = 4.859 [3.925, 5.817]`, `cv_burstiness = 0.280 [0.257, 0.312]`
  - Paired `HB - Rand` (`n=30`): cliché diff **`-2.122 [-3.233, -1.073]`**, burstiness diff **`+0.034 [+0.014, +0.052]`**.
  - Confirms exemplar composition still adds significant stylistic separation even after removing the prompt-token length confound.

---

## Stage 3 Findings: 4-Way `DPO-286` Ablation (`Qwen/Qwen3-4B`)

Across `30` prompts x `3` seeds (`540` essays archived in `reports/v03_stage3_dpo_raw_outputs.jsonl`, `reports/v03_stage3_dpo_ablation_results.json`):
- **Scale (`50 -> 286` pairs) did not fix standard DPO:** `dpo_50_repro` (`47/50`, `10.661` clichés, `0.230` burstiness) and `dpo_286_standard` (`46/50 (-1)`, `11.240`, `0.234`) performed similarly.
- **Individual regularizers moved only one dimension:** `dpo_286_entropy_only` lifted burstiness (`0.234 -> 0.273`) at `45/50 (-2)` without cutting clichés (`11.259`); `dpo_286_cliche_only` nudged clichés (`12.456 -> 10.255`) at `46/50 (-1)` with flat burstiness (`0.232`).
- **Combined regularizers worked on style but tripped the reasoning guardrail (`FN-04`):** `dpo_286_combined` cut clichés by **`46.7%`** (`12.456 -> 6.639 [5.519, 7.892]`) and lifted burstiness (`0.234 -> 0.292 [0.271, 0.311]`), **but dropped `GSM8K-50` from `47/50` to `44/50` (`delta = -3`)**, crossing our preregistered `<= 2/50` tolerance.

---

## Stage 4 Findings: Cross-Scale & Cross-Family Generalization

Across `30` prompts x `3` seeds (`reports/v03_stage4_generalization_results.json`, `reports/v03_stage4_raw_outputs.jsonl`):
- **`Qwen/Qwen3-8B` (`2x` scale):** `kv_high_burstiness` generalized cleanly (`46/50 (-1)` `GSM8K-50`, `2.629` clichés/1k, `0.325` burstiness, `0.848` `MATTR-50`). `dpo_286_combined` held `46/50 (-1)` on `8B` and lowered clichés (`1.876`), **but collapsed `MATTR-50` (`0.863 -> 0.722`)** via repetitive noun-phrase looping.
- **`mistralai/Mistral-7B-Instruct-v0.3` (independent family, `FN-05`):** Neither intervention transferred. `kv_high_burstiness` increased clichés (`7.228 -> 8.802`) and dropped `GSM8K-50` **`-7/50`** (`28/50 -> 21/50`), while off-policy `dpo_286_combined` collapsed `GSM8K-50` **`-17/50`** (`28/50 -> 11/50`) and `MATTR-50` (`0.726`).

---

## Stage 5 Findings: Blind Human Evaluation (`Qwen/Qwen3-8B`, `FN-06`)

Across `30` blind randomized pairs (`matched_baseline` vs. `kv_high_burstiness`, seed `42`, `reports/v03_stage5_human_ratings.json`, `reports/v03_stage5_human_summary.json`):
- **Primary Naturalness (`FAIL`):** `11` vs `11` (`50.00%`, `8` ties, Wilson 95% CI `[30.7%, 69.3%]`; initial pass before 1-pair `plos_0019` audit was `10` vs `12` = `45.45%`). Did not clear the preregistered `>= 65%` gate.
- **Specificity (`FAIL`):** `9` vs `13` (`40.91%`, `8` ties, `[23.3%, 61.3%]`; initial `8` vs `14` = `36.36%`).
- **Sentence Flow (`PASS`):** `13` vs `7` (`65.00%` on `20` decisive pairs, `10` ties, `[43.3%, 81.9%]`; initial `13` vs `8` = `61.90%`).
- **Simple Observation:** Surface stylometry gains (`-75.6%` clichés, `+44.6%` burstiness) translated into better **Sentence Flow** (`65.0%`), but did not yield an overall **Naturalness** win (`50.0%`). Extreme burstiness (`0.75` on `plos_0004`) even caused choppy, slogan-like prose that the human rater rejected across all 3 dimensions.
- **Human & Methodology Limitations:** Single annotator ($n=1$), small sample ($N=30$), and semantic fatigue from reading `60` ~175-word passages in one sitting (Trials 1-20: `60.0%` Naturalness, `15%` Flow ties; Trials 21-30: `14.3%` Naturalness, `60%` Flow ties). Future rounds must split into shorter `10-15` pair sessions with multiple independent raters.

---

## Remaining `v0.3.0` Core Concepts To Own
1. Audit `metrics.py` edge cases (`MATTR-50`, `cv_burstiness`, cliché counter).
2. Trace `train/dpo.py` & `train/v03_dpo.py` (why entropy + cliché regularizers moved style on `Qwen3-4B` but broke `GSM8K-50` `-3/50`).
3. Own the end-to-end `v0.3.0` System Pipeline story (`FN-04` to `FN-06`, Goodhart's Law).

---

## Future `v0.3.0+` Ideas (Logged `2026-12-02`)
1. **Full `v0.3.0` Technical Roadmap:** [docs/V03_ROADMAP.md](docs/V03_ROADMAP.md) — covers Manush's entropy-floor + cliché-penalty DPO loss, `286`-pair (`70/30`) DPO scale-up, cross-scale/cross-family (`Qwen3-4B`, `Qwen3-8B`, `Mistral-7B-Instruct-v0.3`), `KV` exemplar sensitivity, and order-swapped `Qwen3-14B` blind pairwise judge.
2. **Pre-Audit vs. Post-Audit Colab Failure Note:** First-pass Colab notebook failed on guessed symbol names (`score_document`) and `4-bit Params4bit` vs. `InPlaceTTTAdapter.adapt()` (`requires_grad_(True)`); caught only on forced self-audits.
