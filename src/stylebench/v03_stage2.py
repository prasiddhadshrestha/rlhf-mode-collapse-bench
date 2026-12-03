"""Stage 2 KV exemplar-sensitivity builder with length-matched multi-set controls."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from stylebench.benchmark import load_jsonl
from stylebench.corpus import load_modern_corpus
from stylebench.tokenizer import split_sentences
from stylebench.v03_contract import ESSAY_SYSTEM_PROMPT


@dataclass(frozen=True)
class ExemplarSet:
    """Single 2-excerpt contextual steering set with provenance and length metadata."""

    category: str
    set_id: str
    source_ids: tuple[str, str]
    excerpts: tuple[str, str]
    char_lengths: tuple[int, int]
    total_chars: int

    def build_system_prompt(self) -> str:
        return (
            "Adopt the exact sentence-length rhythm, candid directness, and concrete prose "
            "style of the two reference excerpts below. Avoid generic AI transition phrases "
            "and flat uniform sentence cadence. Output plain prose paragraphs only.\n\n"
            f"Reference Excerpt 1:\n{self.excerpts[0]}\n\n"
            f"Reference Excerpt 2:\n{self.excerpts[1]}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _trim_at_sentence_boundary(text: str, target_chars: int) -> str:
    """Trim text cleanly at sentence boundaries near target_chars without mid-word cuts."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= target_chars:
        return cleaned
    sentences = split_sentences(cleaned)
    chosen: list[str] = []
    running = 0
    for sent in sentences:
        add_len = len(sent) + (1 if chosen else 0)
        if chosen and running + add_len > target_chars:
            break
        chosen.append(sent)
        running += add_len
    return " ".join(chosen) if chosen else cleaned[:target_chars].rsplit(" ", 1)[0]


def _make_shuffled_control(
    pool_texts: list[str],
    target_chars: tuple[int, int],
    seed: int,
) -> tuple[str, str]:
    """Build a length- and domain-vocabulary-matched control by shuffling sentences."""
    rng = random.Random(seed)
    all_sents: list[str] = []
    for text in pool_texts:
        all_sents.extend(split_sentences(" ".join(text.split())))
    rng.shuffle(all_sents)

    excerpts: list[str] = []
    idx = 0
    for target in target_chars:
        buf: list[str] = []
        running = 0
        while idx < len(all_sents):
            sent = all_sents[idx]
            idx += 1
            add_len = len(sent) + (1 if buf else 0)
            if buf and running + add_len > target:
                break
            buf.append(sent)
            running += add_len
        excerpts.append(" ".join(buf))
    return excerpts[0], excerpts[1]


def build_stage2_exemplar_sets(
    train_plos_path: Path,
    human_bursty_path: Path,
    *,
    target_chars_per_excerpt: int = 1100,
    seed: int = 42,
) -> dict[str, list[ExemplarSet]]:
    """Build 3 length-matched exemplar sets per category (kv_plos, kv_high_burstiness, control)."""
    plos_recs = load_modern_corpus(train_plos_path)
    bursty_recs = load_jsonl(human_bursty_path)
    if len(plos_recs) < 12:
        raise ValueError("Need at least 12 disjoint PLOS records for 3 exemplar sets + control.")
    if len(bursty_recs) < 6:
        raise ValueError("Need at least 6 human_public_domain records for 3 bursty sets.")

    plos_sets: list[ExemplarSet] = []
    for idx, label in enumerate(("plos_set_a", "plos_set_b", "plos_set_c")):
        r1, r2 = plos_recs[idx * 2], plos_recs[idx * 2 + 1]
        e1 = _trim_at_sentence_boundary(r1.text, target_chars_per_excerpt)
        e2 = _trim_at_sentence_boundary(r2.text, target_chars_per_excerpt)
        plos_sets.append(
            ExemplarSet(
                category="kv_plos",
                set_id=label,
                source_ids=(r1.id, r2.id),
                excerpts=(e1, e2),
                char_lengths=(len(e1), len(e2)),
                total_chars=len(e1) + len(e2),
            )
        )

    bursty_sets: list[ExemplarSet] = []
    for idx, label in enumerate(("hb_set_a", "hb_set_b", "hb_set_c")):
        r1, r2 = bursty_recs[idx * 2], bursty_recs[idx * 2 + 1]
        e1 = _trim_at_sentence_boundary(r1.text, plos_sets[idx].char_lengths[0])
        e2 = _trim_at_sentence_boundary(r2.text, plos_sets[idx].char_lengths[1])
        bursty_sets.append(
            ExemplarSet(
                category="kv_high_burstiness",
                set_id=label,
                source_ids=(r1.id, r2.id),
                excerpts=(e1, e2),
                char_lengths=(len(e1), len(e2)),
                total_chars=len(e1) + len(e2),
            )
        )

    control_pool = [r.text for r in plos_recs[6:18]]
    control_sets: list[ExemplarSet] = []
    for idx, label in enumerate(("rand_set_a", "rand_set_b", "rand_set_c")):
        e1, e2 = _make_shuffled_control(
            control_pool,
            plos_sets[idx].char_lengths,
            seed=seed + idx,
        )
        control_sets.append(
            ExemplarSet(
                category="kv_random_control",
                set_id=label,
                source_ids=("plos_shuffled_pool_1", "plos_shuffled_pool_2"),
                excerpts=(e1, e2),
                char_lengths=(len(e1), len(e2)),
                total_chars=len(e1) + len(e2),
            )
        )

    return {
        "kv_plos": plos_sets,
        "kv_high_burstiness": bursty_sets,
        "kv_random_control": control_sets,
    }


def stage2_baseline_prompt() -> str:
    """Return the exact matched baseline system prompt for Stage 2."""
    return ESSAY_SYSTEM_PROMPT
