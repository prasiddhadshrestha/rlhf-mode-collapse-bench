# rlhf-mode-collapse-bench v0.4.0: claim check (2026-12-18)

Checked: main = tag v0.4.0 = f969506 (merge 6a0b584 of feat branch 17b9f6a); prasi.dev 183f62b + b800074 (live note matches the repo text).
Not checked: the GitHub Release page for v0.4.0 (GitHub API not reachable from here).

## What I ran
- `uv run python scripts/reproduce_v040.py`: output JSON identical to the committed `v040_repro_summary.json`.
- `pytest`: 59 passed. `ruff check .`: clean. `mypy src`: clean.
- Re-read every Phase 1 and Phase 2 number in README, FN-07 and the prasi.dev note against the archived JSONs. All match (rounding is float-correct).
- Raw zip: 600 samples per arm, chunk seeds [20260401, 20260411], clamp vs default 120/600 byte-identical. Confirmed.
- Phase 2 config (notebook): 4 x 2 batch, 8 generations = 1 prompt per step, 200 of 400 train prompts seen, max 300 new tokens, reward = correctness (strict ####) + 0.2 format bonus. Matches the README.

## Verdict
Numbers are right and reproduce. The CAN / MUST NOT bounds hold (no "RL caused Phase 1", no "GRPO improved math").
One overclaim, repeated in 5 places: "no detectable diversity shift".

## The one real problem
Phase 2 reports GSM8K cosine (flat) but leaves out GSM8K opening-bigram entropy, which fell at every checkpoint:
1.7875 -> 1.7793 -> 1.7229 -> 1.6670 -> 1.6545 nats (min across prompts 1.20 -> 0.87). Distinct-2 and MATTR drift the same way, slightly.
"Detectable" was never tested: Phase 2 archived only per-checkpoint means, so no confidence interval can be computed.
Honest reading: cosine flat, openings narrowed in one run, significance unknown.

### Exact replacements
1. README surprise 5, last sentence. Replace
   "and neither GSM8K-40 nor `30` prose prompts showed a detectable diversity shift at this small training scale (`1,600` completions)."
   with
   "Diversity is unsettled at this scale (`1,600` completions): GSM8K cosine stayed flat (`0.885 -> 0.886`), but GSM8K opening-bigram entropy fell at every checkpoint (`1.79 -> 1.65 nats`), and with one run and no per-prompt data archived we cannot test whether that drop is real."
2. README Phase 2 takeaway. Replace "Prose opening-bigram entropy stayed flat (`2.76 -> 2.75 nats`)." with
   "Prose opening-bigram entropy stayed flat (`2.76 -> 2.75 nats`); GSM8K opening-bigram entropy fell at every checkpoint (`1.79 -> 1.65 nats`), not tested for significance (one run, per-prompt values not archived)."
3. FN-07 heading. Replace "Raised Strict `pass@1` via Format Learning, Not Reasoning or Measurable Homogenization" with
   "Raised Strict `pass@1` via Format Learning, Not Reasoning; Diversity Effect Untested".
   FN-07 Surface 1 line: after "Clean pairwise cosine stayed flat (`0.8850 -> 0.8859`)." add "Opening-bigram entropy fell at every checkpoint (`1.79 -> 1.65 nats`); no CI possible from the archived summary."
4. Plot `v040_grpo_format_vs_diversity.png` right panel (scripts/generate_v040_plots.py:350). Replace title "No Detectable Diversity Shift at 200-Step LoRA Scale" with "Cosine Flat; GSM8K Openings Narrowed (1 Run, No CIs)". Regenerate.
5. scripts/reproduce_v040.py:210 diagnostic_finding. Replace "No detectable diversity change on either surface at this small training scale." with "Cosine flat on both surfaces; GSM8K opening-bigram entropy fell 1.79 -> 1.65 nats (one run, untested)." Re-run the script and commit the regenerated JSON.
6. prasi.dev note (src/content/notes/rlhf-goodhart-gap.mdx:77). Replace "with no detectable diversity shift at that small scale." with "; diversity was not settled at that scale (cosine flat, GSM8K opening-bigram entropy 1.79 -> 1.65 nats in one run)."

## Smaller fixes (polish, same push)
7. KV "partially recovered cross-sample diversity" (README surprise 4 and prasi.dev note). Openings did not recover: paired KV minus instruct opening entropy = +0.03 nats [-0.17, +0.22]. Replace with
   "`KV` steering recovered some cross-sample diversity (`clean cosine 0.8510`, `Self-BLEU-4 0.1367`) but not opening diversity (`0.35` vs `0.32 nats`)".
8. prasi.dev note is missing the Phase 1 boundary the README has. After "...`opening-bigram entropy 2.57 -> 0.32 nats`)" add: "This compares a base model with a distilled, chat-templated instruct model, so it does not isolate RL as the cause."
9. prasi.dev homepage tag (src/pages/index.astro:42) "rlhf-mode-collapse-bench · v0.4.0 · Qwen3-8B": v0.4.0 ran on Qwen3-4B and 1.7B. Use "rlhf-mode-collapse-bench · v0.4.0 · Qwen3 1.7B-8B".

## Right as written (keep)
- Strict pass@1 0.270 -> 0.482, format 35.0% -> 63.4%, pass@1/format 0.761-0.784, pass@20 one item = 0.025.
- pass@1/format: since the strict grader only counts formatted answers and every prompt has 20 samples, this ratio equals pooled accuracy among formatted answers. "Conditional accuracy given format" is a fair label.
- "Almost entirely format": holding accuracy-given-format at 0.771, the format rise alone predicts +21.9 pts vs the observed +21.2.
- Phase 1 table and CIs; 120/600 clamp check; "does not isolate RL"; the 0.7396 vs 0.785 warning; Phase 2 archival boundary.
