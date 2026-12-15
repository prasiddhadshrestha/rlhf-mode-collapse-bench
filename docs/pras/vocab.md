# Plain-English Vocabulary Guide (`rlhf-mode-collapse-bench`)

Simple, zero-jargon definitions of every term used across `v0.1.0`, `v0.2.0`, and `v0.3.0`, plus why it matters in this benchmark.

---

## 1. The Problem & Writing Metrics

### RLHF (Reinforcement Learning from Human Feedback)
- **Plain meaning:** Extra training where humans rate model answers "good" or "bad" so the AI learns to be polite, clear, and helpful.
- **Why it matters here:** It makes models usable assistants, but accidentally trains them to sound like the same corporate template.

### Mode Collapse
- **Plain meaning:** When an AI stops using varied phrasing and keeps falling back on the same small loop of "safe" words and sentence rhythms.
- **Why it matters here:** This is the exact disease we are measuring (`-33.2%` entropy in `v0.1.0`) and trying to cure.

### Clichés / 1k Words (`cliche_per_1k_words`)
- **Plain meaning:** How many obvious AI filler words (*"moreover"*, *"delve"*, *"underscore"*, *"robust"*, *"ultimately"*) show up per 1,000 words of writing.
- **Why it matters here:** Lower means fewer textbook AI tics, though zero clichés alone does not guarantee good writing (`FN-06`).

### Burstiness (`cv_burstiness`)
- **Plain meaning:** How much sentence lengths vary (`standard deviation / average sentence length`).
  - Low burstiness = every sentence is roughly the same medium length (robot metronome).
  - High burstiness = short 4-word punches mixed with longer 25-word explanations (human rhythm).
- **Why it matters here:** Measures whether an intervention breaks the flat AI cadence. Going too high (`0.75` on `plos_0004`) can swing into choppy slogans.

### `MATTR-50` (Moving-Average Type-Token Ratio)
- **Plain meaning:** Vocabulary richness checked across a sliding 50-word window (unique words divided by 50).
- **Why it matters here:** Catches repetitive looping. In Stage 4, `dpo_286_combined` looked great on clichés, but `MATTR-50` exposed it repeating the exact same noun phrases (`0.863 -> 0.722`).

### `Reasoning-50` (Reasoning Guardrail)
- **Plain meaning:** 50 grade-school math word problems used as an IQ sanity check.
- **Why it matters here:** Any style fix that drops `Reasoning-50` by `3` or more questions (`> 2/50` drop) is automatically rejected for making the model dumber (`FN-04`, `FN-05`).

### Entropy (Token Entropy)
- **Plain meaning:** How uncertain or open-ended the model's next-word choices are. Low entropy = narrow, predictable autopilot; higher entropy = wider word choices.
- **Why it matters here:** RLHF narrows token entropy. Pushing entropy up too hard without guardrails breaks math reasoning.

---

## 2. The Interventions (How We Tried to Fix Style)

### KV / Context Prompting (`KV`)
- **Plain meaning:** **Key-Value cache** is the model's short-term working memory of the prompt. Instead of changing the model's permanent weights, we paste human-written style examples into the prompt so the model's attention reads that rhythm before writing.
- **Why it matters here:** Cheapest, safest way to steer style (`v0.2.0` winner on automated metrics) because weights never change.

### `matched_baseline`
- **Plain meaning:** The normal RLHF model writing with the standard essay prompt and **no** style examples.
- **Why it matters here:** The control group we compare every fix against.

### `kv_plos`
- **Plain meaning:** KV prompting using clean scientific prose excerpts from `2005-2022` PLOS papers.
- **Why it matters here:** Tests whether ordinary pre-AI academic prose reduces clichés.

### `kv_high_burstiness`
- **Plain meaning:** KV prompting using human excerpts specifically picked for **high sentence-length variation** (short + long sentences mixed).
- **Why it matters here:** Our strongest automated style intervention (`Qwen3-8B`: `-75.6%` clichés, `+44.6%` burstiness, `<= 1/50` math loss), which we tested against humans in Stage 5.

### `kv_random_control`
- **Plain meaning:** Shuffled/scrambled human control text of the **exact same token length** as `kv_high_burstiness`.
- **Why it matters here:** Proves whether the *style* of the examples matters or if *just adding extra words to the prompt* causes the effect (`391-488` token confound caught in Stage 2).

### TTT (Test-Time Training)
- **Plain meaning:** Temporarily updating the model's weights for a few steps on one reference text right before answering, then resetting the weights back.
- **Why it matters here:** Tested in `v0.1.0` (`8` heavy steps overfit badly) and `v0.2.0` (`1-3` gentle steps, `FN-02`: barely helped style and nudged math down).

### DPO (Direct Preference Optimization)
- **Plain meaning:** Permanently fine-tuning the model on `(chosen, rejected)` pairs so it learns to prefer `chosen` (human prose) and avoid `rejected` (its own cliché prose).
- **Why it matters here:** Tested in `v0.2.0` (`50` pairs, `FN-03`) and `v0.3.0` (`286` pairs, `FN-04`).

### QLoRA
- **Plain meaning:** Compressing the base model to 4-bit memory and only training tiny adapter layers on top.
- **Why it matters here:** Lets us fine-tune `4B` and `8B` models on a single Colab GPU.

### `70/30` Replay
- **Plain meaning:** Mixing **70% style pairs** with **30% math (`GSM8K` train) pairs** during DPO training.
- **Why it matters here:** Prevents catastrophic forgetting (so learning a new writing style doesn't erase math ability).

### Regularizers (`lambda_ent`, `lambda_cliche`)
- **Plain meaning:** Extra math penalties added to the DPO training loss: `lambda_ent` rewards higher word-choice entropy, and `lambda_cliche` directly punishes cliché words.
- **Why it matters here:** In Stage 3, combining both (`dpo_286_combined`) finally moved style (`-46.7%` clichés), **but tripped the `Reasoning-50` guardrail (`-3/50`, paired CI includes zero, `FN-04`)**.

---

## 3. Experimental Hygiene & Statistics

### On-Policy vs. Off-Policy
- **Plain meaning:**
  - **On-policy:** The `rejected` bad essays in DPO were generated by **that exact model** itself.
  - **Off-policy:** Reusing `Qwen3-4B`'s rejected essays to train `Mistral-7B`.
- **Why it matters here:** Off-policy DPO in Stage 4 caused `Mistral-7B` to collapse (`-17/50` on `Reasoning-50`, `FN-05`).

### Prompt-Token Confound
- **Plain meaning:** When Condition A has a longer prompt than Condition B, you don't know if Condition A won because of *better examples* or *just more tokens in context*.
- **Why it matters here:** Caught and fixed in the Stage 2 gap-closer (`348.0` vs. `344.0` matched prompt tokens).

### Goodhart Split (Proxy vs. Human Reality)
- **Plain meaning:** When a metric you optimize (`clichés/1k`, `burstiness`) improves on paper, while the actual human goal (`naturalness`) does not.
- **Why it matters here:** Stage 5 (`FN-06`): `kv_high_burstiness` crushed automated metrics, yet on the primary initial blind pass **Naturalness was `45.5%` (`10/22`, `FAIL`)** and **Sentence Flow was `61.9%` initial (`65.0%` after one post-unblinding correction, `p = 0.26`, not significant)**.

### Wilson 95% Confidence Interval (Wilson CI)
- **Plain meaning:** A statistical range showing how uncertain a win-rate percentage is when the sample size is small (like `22` decisive pairs out of `30`).
- **Why it matters here:** Explains why `11/22` (`50.0%`) has a wide range (`[30.7%, 69.3%]`): `N=30` with `n=1` rater is noisy, not final proof.
