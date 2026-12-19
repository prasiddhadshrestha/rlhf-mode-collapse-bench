# v0.4.1 plan: does GRPO improve the math, not just the format?

Written 2026-12-18 for GIT to build from. Commit this file (or its PREREG section) to the repo BEFORE any real run; the commit hash is the proof that the pass/fail rules came first.

## One-line thesis
With format taken out of both the reward and the score, does GRPO raise Qwen3-1.7B-Base's GSM8K accuracy by more than a random-reward run does, and does the gain hold on problems the model can't have memorized?

## Why v0.4.0 couldn't answer it
- Strict grader only counts "#### <num>", so learning the format looked like learning math (+21 pts, accuracy-given-format flat at ~0.77).
- 1 prompt per step: if all 8 answers to that prompt score the same, the group has zero advantage (no gradient). With a base model that already scores 75.4% on GSM8K (Qwen3 tech report, Table 8, 4-shot CoT), many steps likely learned nothing.
- LoRA lr 5e-6 is low for LoRA (see below). One seed. Train log and raw samples lost. TRL version unpinned, so even the loss formula isn't recorded.

## Design (each choice and why)
| Choice | Value | Why |
| --- | --- | --- |
| Model | Qwen3-1.7B-Base, LoRA r=16, alpha=32, all linear layers | Same as v0.4.0, so the only changes are the ones below. |
| Reward | 1 if lenient answer = gold, else 0. No format bonus. | Removes format from what is rewarded. SimpleRL-Zoo drops format rewards because they hurt exploration. |
| Lenient parser | Cut the completion at the first "\nQuestion:" (or "\nProblem N:"). Ignore "####" entirely and take the last numeric literal in the cut text. Same parser at step 0 and every checkpoint. | Pilot audit showed Qwen3-1.7B-Base uses "####" as a per-step bullet (33/40 strict-vs-lenient disagreements ended with gold after multiple "####" lines). Ignoring "####" prevents format leakage between real and coin-flip rewards. |
| Stop string | "\nQuestion:" in training and eval generation (generation_kwargs) | Same reason; also shortens rollouts. |
| Prompts per step | 16 prompts x 8 generations = 128 completions per step | 16x the signal of v0.4.0. |
| Train set | GSM8K train, filtered to problems the step-0 model solves 1 to 7 times out of 8 (lenient) | Groups that are all right or all wrong give zero gradient (DAPO's reason for dynamic sampling). Filtering once up front does the same job simply. Report how many survive. |
| Steps | 200, checkpoints at 0, 50, 100, 150, 200 | Matches v0.4.0's trajectory shape. |
| LR / KL | lr 5e-5, beta 0.01 (as agreed) | LoRA's best lr is about 10x full fine-tuning's, for RL too (Schulman et al., "LoRA Without Regret", Thinking Machines, Sept 2025). TRL's default beta is now 0.0; 0.01 is a small, stated choice. |
| Loss | loss_type="dapo", scale_rewards="group", mask_truncated_completions=True, set explicitly | TRL's current defaults except masking; DAPO-style token-level loss avoids the length bias of the original GRPO loss (Dr. GRPO). Writing them out protects against default changes. |
| Max length | 512 new tokens, temperature 0.8, top_p 0.95 | 300 cut off ~25-30% of v0.4.0 answers. |
| Seeds | 3 training seeds (42, 1337, 2026) | One run can't separate an effect from luck. |
| Control | 1 run with random reward (each completion gets 1 or 0 by coin flip), seed 42 | Random rewards raised Qwen2.5-Math accuracy almost as much as real ones (Shao et al., Spurious Rewards, 2025), through GRPO's clipping amplifying what the model already does. Pre-registered escalation: if this run's gain is at least half the real runs' mean gain, run 2 more control seeds before writing anything. |
| Versions | Pin exact trl, vllm, transformers, peft, torch; write pip freeze into the summary JSON | v0.4.0 can't say which loss it used. |

## Evaluation
- Primary: lenient pass@1 on a fixed 500-problem GSM8K test subset (seeded pick, ids committed) x 8 samples, at every checkpoint.
- Contamination check: lenient pass@1 on GSM-Symbolic "main" (Mirzadeh et al., 2024), 500 instances (5 per template x 100 templates) x 8 samples, at step 0 and 200. GSM8K test text is likely in Qwen's pretraining data; on clean problems, only correct rewards gave lasting gains in Wu et al. 2025. License is CC BY-NC-ND: commit ids and completions, not the questions.
- Noise floor (A/A test): evaluate step 0 twice with different sampling seeds. The gap between the two is what "no change" looks like.
- Secondary, reported but not used for pass/fail: strict #### rate and strict pass@1; mean completion length; truncation rate; pass@k curve on 100 GSM8K problems x 64 samples at step 0 and 200 (Yue et al. 2025: RL raises pass@1 but base models win at large k, which is this repo's mode-collapse question); GSM8K opening-bigram entropy and cosine with per-prompt 95% CIs.
- Dropped: prose surface. It was flat in v0.4.0 and doesn't serve the math question.

## Pre-registered pass / fail (fixed before the main runs)
Gain = lenient pass@1 at step 200 minus step 0, on the 500 GSM8K problems, 95% CI by bootstrap over problems (paired).
- **Pre-run amendment (2026-12-18, before any main run):** Because GSM-Symbolic's 500 items are 100 templates x 5 consecutive variants each (correlated within template), the GSM-Symbolic 95% CI uses a **paired cluster bootstrap over the 100 templates** (averaging each template's 5 variants first), not 500 i.i.d. items.
Threshold T = max(3 points, 2 x the A/A gap).
- **Locked from refreshed A100 pilot (`2026-12-18`, ignore-`####` lenient parser):**
  - Step-0 A/A Eval A (`seed=1001`): `lenient pass@1 = 0.7208` (`strict = 0.2790`, `fmt = 36.63%`, `trunc = 2.03%`).
  - Step-0 A/A Eval B (`seed=2002`): `lenient pass@1 = 0.7145` (`strict = 0.2622`, `fmt = 35.10%`, `trunc = 2.08%`).
  - **A/A Gap:** `0.0063` (`0.63` pts) -> **LOCKED `T = 0.0300` (`3.00` percentage points)**.
  - **Filtered GSM8K Train Set (`reports/v041_grpo/pilot/v041_gsm8k_train_filtered_ids.json`):** `3,995 / 7,473` kept (`0/8: 193`, `8/8: 3,285`).
  - **Locked Environment (`reports/v041_grpo/pilot/pinned_requirements.txt`):** `torch==2.14.0+cu130`, `transformers==5.24.1`, `trl==1.20.0`, `vllm==0.35.0`, `peft==0.22.0`, `datasets==5.2.0`, `accelerate==1.16.0`.
  - **Pilot 20-step speed & health (`seed=0`, excluded):** `15.83 s/step` (`52.8 min` projected per 200-step run), `87.0%` median GPU util, `20.8 GB` peak VRAM, `0` stop-string violations, `entropy 0.207 -> 0.146`, `lr = 5e-5` kept (reward did not fall).
- PASS: all 3 real seeds gain at least T with CI above 0; the real seeds' mean gain beats the random-reward gain by at least T; and GSM-Symbolic gain has CI above 0 in at least 2 of 3 seeds.
- FAIL: real mean gain below 1 point, or real mean gain minus random-reward gain below 1 point.
- Anything else: INCONCLUSIVE, reported as such.

## Confounds and how each is handled
1. Format: not rewarded, not in the primary score.
2. Run-on answers: stop string + ignore-`####` last-number parser, identical at every checkpoint.
3. RL nudging without learning the reward: random-reward control.
4. Memorized test answers: GSM-Symbolic.
5. Sampling noise: 500 x 8 eval, paired bootstrap, A/A floor.
6. Seed luck: 3 seeds; report each seed, not just the mean.
7. Longer answers alone: report length; a gain that only comes with much longer answers is stated as such.
8. Truncation: masked in training; if any checkpoint truncates more than 5%, also report accuracy on non-truncated answers.
9. Parser gaming: unit tests for the parser; Pras reads 30 random rewarded (`lenient_correct == True`) completions from the final `step_200` eval file (`eval/gsm8k_test500_step_200.jsonl.gz`) and labels each "real solution / lucky / gamed".
10. Training-set filter: stated; it changes what the model practises on, not what it is tested on.
11. `vllm_importance_sampling_correction=False`: required by `trl==1.20.0` to keep exact `top_p=0.95` without adding `top_k`; held identical across all 4 arms.
12. Pilot fallback check caveat: deleting `"#### <num>"` from strict-correct completions understates last-number accuracy because removing the stated final answer leaves an earlier intermediate number last (and pilot showed `####` is often used as a step bullet).

## What gets archived, and when
After every run/checkpoint on Google Drive (`MyDrive/rlhf_v041/main_runs/`, with SHA-256 hashes recorded in the summary JSONs; summary + key artifacts committed to repo / release assets after the runs):
- all eval completions with parsed answer, lenient and strict scores;
- all training rollouts with rewards (jsonl.gz);
- trainer log_history (reward mean/std, frac_reward_zero_std, KL, entropy, clip ratios, completion length);
- config, seeds, pip freeze, LoRA adapter.
The run is resumable from the last checkpoint. Nothing is summarised without the raw file next to it.

## Pilot (excluded from results)
20 steps, seed 0: time per step, GPU memory, frac_reward_zero_std, entropy; read 20 step-0 completions for run-ons; run the A/A eval to set T. If entropy collapses or reward falls in the pilot, drop lr to 2e-5 before the main runs, and write that down in the prereg.

## Compute (A100, estimate; the pilot replaces it with a measurement)
Needs vLLM generation inside TRL (use_vllm=True, colocate). My estimate for 1.7B: about 20-30 s per step, so 70-100 min of training per run, plus about 20 min of eval per run and a one-off 20 min for the train-set filter.
4 runs (3 real + 1 control) + filter + pilot: about 8-9 A100 hours. Escalation (2 more control seeds): about 3-4 more hours.

## What you can claim under each outcome
- PASS: "Across 3 seeds, GRPO with a format-free correctness reward raised Qwen3-1.7B-Base's GSM8K accuracy by X points [CI], more than a random-reward run, and the gain held on GSM-Symbolic." Not: new reasoning ability (look at the pass@k curve), other models or scales, or anything about homogenization beyond the secondary numbers.
- PASS on GSM8K, not on GSM-Symbolic: "Gains appeared on GSM8K but not on fresh variants, consistent with surfacing memorized answers." Not: improved math.
- Random reward gains about as much: "RL raised accuracy, but a random reward did too, so the gain didn't come from the correctness signal." This is itself a finding: a check of Shao et al. on Qwen3.
- FAIL: "At this scale, correctness-reward GRPO did not raise format-independent accuracy; v0.4.0's jump was format." Not: GRPO doesn't work.
- pass@1 up, pass@64 down: "consistent with Yue et al.: RL sharpened the model toward answers it already had and narrowed its spread." One model, one task.

## Questions you should be able to answer
1. Why can't strict pass@1 answer this, and what does the lenient score measure that it doesn't?
2. If the random-reward run gains as much as the real one, what did RL actually do?
3. Why test on GSM-Symbolic as well as GSM8K?
4. What's the smallest gain this design can see, and how do you know?
5. Why 16 prompts per step and the difficulty filter: what is a zero-advantage group?
6. If pass@1 rises but pass@64 falls, what does that mean for this repo's mode-collapse story?

## Sources (checked 2026-12-18)
- Shao et al., "Spurious Rewards: Rethinking Training Signals in RLVR", arXiv 2506.10947 (ICML 2026).
- Wu et al., "Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination", arXiv 2507.10532 (AAAI).
- Yue et al., "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?", arXiv 2504.13837 (NeurIPS 2025 oral).
- Zeng et al., "SimpleRL-Zoo", arXiv 2503.18892.
- Schulman et al., "LoRA Without Regret", Thinking Machines blog, 2025-09-29.
- Mirzadeh et al., "GSM-Symbolic", arXiv 2410.05229; dataset apple/GSM-Symbolic.
- Qwen3 Technical Report, arXiv 2505.09388, Table 8 (Qwen3-1.7B-Base GSM8K 75.44).
- TRL GRPOConfig, trl 1.20.0 source (defaults: beta 0.0, loss_type "dapo", scale_rewards "group"); DAPO arXiv 2503.14476; Dr. GRPO arXiv 2503.20783.
