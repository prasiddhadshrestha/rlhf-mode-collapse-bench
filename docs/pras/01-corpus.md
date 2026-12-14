# 01: Corpus Bouncer (`src/stylebench/corpus.py`)

**Scope:** Permissive-license (`2005-2022`) prose curation and SHA-256 split disjointness

## Mental Model
`corpus.py` is the bouncer at the door before any `v0.2.0` run touches human prose data.

## 4 Rules Enforced
1. **Length floor (`>= 80` words):** Rejects short snippets without enough rhythm signal.
2. **Pre-ChatGPT window (`2005 <= year <= 2022`):** Prevents post-2022 AI web contamination and pre-2005 archaic prose.
3. **Permissive license only (`CC0`, `CC-BY`, `MIT`, `Public Domain`):** Keeps the dataset legally publishable.
4. **Zero duplicates & zero train/eval leakage (`normalize_text_hash`):** Lowercases, collapses spaces, hashes with SHA-256, and fails immediately if any text repeats or leaks across train and eval splits.
