# Future Directions & Open Collaboration Ideas

Built something fun here, hit real walls, and left the doors open. If you are a fellow student, ML tinkerer, or researcher who wants to fork this repo, test a hunch, or collaborate, here are the most interesting open threads straight out of `v0.1.0` to `v0.3.0`.

---

## 1. Fix the Human Eval Bottleneck (Multi-Rater + Short Sprints)
- **What we hit (`FN-06`):** Reading `30 x 2 = 60` ~175-word essays in one sitting fatigued a single rater (Trials 1-20: Naturalness `10-5`, `66.7%`, Flow ties `4/20` vs. Trials 21-30: Naturalness `1-6`, `14.3%`, Flow ties `6/10`).
- **Fun next step:** Split `v03_stage5_human.py` into `10`-pair mini-sessions across `3-5` independent readers, measure inter-rater agreement, and run the paired order-swapped `Qwen3-14B` LLM judge alongside them to see if LLM judges fall for the exact same surface-metric Goodhart trap humans caught.

## 2. Beat the Flow vs. Specificity Trade-Off in KV Prompting
- **What we hit:** `kv_high_burstiness` had `61.9%` initial Sentence Flow (`65.0%` after one post-unblinding correction, `p = 0.26`, not significant), dropped **Specificity (`40.9%`)**, and failed **Primary Naturalness (`45.5%` initial, `50.0%` post-correction)**.
- **Fun next step:** Curate few-shot exemplars that combine **high sentence-length variation** with **dense concrete facts/nouns**, and test whether the model stops drifting into punchy-but-vague slogans.

## 3. Build a "Choppiness Detector" (Beyond Naive Burstiness)
- **What we hit (`plos_0004`):** Automated metrics gave `kv_high_burstiness` `0.0` clichés and `0.75` burstiness, yet a blind human rejected it on all 3 dimensions because it echoed the paper title and wrote clipped bumper-sticker lines.
- **Fun next step:** Add a natural-cadence / coherence guard to `metrics.py` that flags artificial staccato choppiness and echoed headers instead of blindly rewarding higher `cv_burstiness`.

## 4. Clean On-Policy Cross-Family Check (`Mistral`, `Llama`, `Gemma`)
- **What we hit (`FN-05`):** `kv_high_burstiness` failed on `Mistral-7B-Instruct-v0.3` (`-7/50` `Reasoning-50`, clichés rose), and our `Mistral` DPO run was confounded by reusing `Qwen3-4B` rejected essays (off-policy).
- **Fun next step:** Generate true on-policy rejected essays for `Mistral-7B`, `Llama-3.1-8B`, or `Gemma-2-9B` and map which model families actually respond to KV steering vs. weight adaptation.

## 5. Stop `MATTR-50` Phrase-Looping in Regularized DPO
- **What we hit (`FN-04`, `FN-05`):** Turning on both entropy-floor and cliché penalties (`dpo_286_combined`) cut clichés ~47%, but tripped our `Reasoning-50` guardrail on `4B` (`-3/50`, paired CI includes zero) and collapsed `MATTR-50` (`0.863 -> 0.722`) on `8B` via repetitive noun-phrase loops.
- **Fun next step:** Add a repetition / n-gram diversity guard or stronger KL-to-reference anchor in `v03_dpo.py` and see if you can keep the cliché drop without losing lexical variety or math accuracy.

---

*If you test any of these on a fork or want to compare notes, open an issue or PR with your `reports/*.json` telemetry and what broke.*
