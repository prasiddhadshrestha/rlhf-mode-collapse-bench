# The 2-Minute Story (`rlhf-mode-collapse-bench`)

*A plain-English narrative of what I built, what broke, and what surprised me across `v0.1.0` -> `v0.3.0`. Built for coffee chats and ML interviews without drowning in decimals.*

---

## The Hook (30 Seconds)
Post-training (preference tuning, or for small Qwen3 models, strong-to-weak distillation from preference-tuned teachers) makes LLMs polite and helpful, but it narrows their writing into repetitive corporate templates (*"delve"*, *"moreover"*, uniform sentence lengths). I built an empirical benchmark to test whether you can recover natural human prose **without losing accuracy on our 50-item synthetic reasoning check (`Reasoning-50`)**.

The punchline: **prompting (`KV`) crushed all our automated style metrics with no clear loss on `Reasoning-50` (`-1/50`), yet a 30-pair single-rater blind check failed Naturalness (`45.5%` initial, `50.0%` after one post-unblinding correction)**. Fixing surface counters (fewer clichés, varied sentence lengths) gave `61.9%` initial Sentence Flow (`65.0%` after one post-unblinding correction, `p = 0.26`, not significant), and did not make the writing feel more natural overall (Goodhart's Law).

---

## The 4-Step Progression

### 1. Weight Updates Kept Breaking Either Fluency or Math (`v0.1.0` & `v0.2.0`)
- **Heavy Test-Time Training (`8` steps, `v0.1.0`):** Overfit the reference passage and hurt fluency.
- **Gentle TTT (`1-3` steps) & `50`-pair DPO (`v0.2.0`):** Barely moved style, yet still nudged math accuracy down (`FN-02`, `FN-03`).
- **Surprise:** Simply pasting human-written excerpts into the prompt (**KV / context prompting**) cut AI clichés **~63%** with **zero math loss**, without touching a single weight.

### 2. Controlled Prompting vs. Scaled DPO (`v0.3.0` Stages 2 & 3)
- **Catching a Hidden Confound (Stage 2):** Even *shuffled* control text in the prompt cut clichés **~49%**, meaning prompt length alone was doing half the work. Once we matched prompt token counts (`348` vs. `344`), high-burstiness human examples still beat the shuffled control cleanly while keeping all `9` sets within our `<= 2/50` math tolerance.
- **Isolating DPO Knobs (Stage 3):** Scaling DPO (`50 -> 286` pairs) still did nothing until we turned on both an entropy-floor bonus and a cliché penalty together (`dpo_286_combined`). That finally cut clichés **~47%**, **but dropped math `-3/50`**, tripping our reasoning guardrail (`FN-04`).

### 3. Generalization Check: Same Family Held, New Family Failed (`Stage 4`, `FN-05`)
- **`Qwen3-8B` (2x bigger):** `kv_high_burstiness` scaled cleanly (**~76%** fewer clichés, higher burstiness, `-1/50` math). Meanwhile `dpo_286_combined` passed math (`-1/50`) **but collapsed vocabulary into repetitive phrase loops**.
- **`Mistral-7B-Instruct-v0.3` (new family):** Neither worked. Prompting raised clichés and dropped math `-7/50`; off-policy DPO crashed math `-17/50`. We refused to claim universal transfer.

### 4. The Reality Check: Blind Human Eval Caught a Goodhart Gap (`Stage 5`, `FN-06`)
- Automated metrics said `kv_high_burstiness` on `Qwen3-8B` was a clean winner.
- In a **30-pair blind human check** (`matched_baseline` vs. `kv_high_burstiness`):
  - **Sentence Flow:** **`61.9%` initial (`13` vs `8`, `FAIL`); `65.0%` (`13` vs `7`, `p = 0.26`, not significant)** after one post-unblinding correction.
  - **Specificity:** **`36.4%` initial (`8` vs `14`); `40.9%` (`9` vs `13`)** post-correction -> Baseline stayed more concrete.
  - **Primary Naturalness:** **`45.5%` initial (`10` vs `12`, `FAIL`); `50.0%` (`11` vs `11`, `FAIL` vs. `65%` gate)** post-correction -> Extreme burstiness sometimes turned into choppy slogan sentences (e.g. `plos_0004`).
- **Honest Methodology Lesson:** Running `30 x 2 = 60` ~175-word passages with a single human rater ($n=1$, the author) in one sitting caused late-session fatigue (Trials 1-20: Naturalness `10-5`, `66.7%`, Flow ties `4/20` vs. Trials 21-30: Naturalness `1-6`, `14.3%`, Flow ties `6/10`). Future human evals need `10-15` pair blocks across multiple independent raters.

---

## If They Ask "Where Are the Receipts?"
- **Exact tables & CI numbers:** [README.md](../../README.md)
- **All 6 documented failures (`FN-01` to `FN-06`):** [docs/pras/failure-nodes.md](failure-nodes.md)
- **Plain-English term definitions:** [docs/pras/vocab.md](vocab.md)
- **Preregistered rules (frozen before Stage 2):** [docs/V03_ROADMAP.md](../V03_ROADMAP.md)
