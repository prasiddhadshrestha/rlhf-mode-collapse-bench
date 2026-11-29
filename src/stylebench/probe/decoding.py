"""Zero-training decoding physics presets and BPE-safe RLHF cliche logit bias."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Canonical single-word RLHF cliche roots penalized in logit space before Softmax.
CLICHE_BIAS_TERMS: tuple[str, ...] = (
    "moreover",
    "furthermore",
    "additionally",
    "delve",
    "delving",
    "tapestry",
    "testament",
    "underscore",
    "underscores",
    "crucial",
    "navigate",
    "navigating",
    "foster",
    "fostering",
    "nuanced",
    "multifaceted",
    "paramount",
    "pivotal",
    "seamless",
    "robust",
    "leverage",
    "intricate",
    "profound",
    "ultimately",
    "landscape",
)


@dataclass(frozen=True)
class DecodingPreset:
    """Controlled generation configuration for Module 2 zero-training ablation."""

    name: str
    model_id: str
    mode: str  # "base" or "instruct"
    temperature: float
    top_p: float
    min_p: float | None
    repetition_penalty: float
    cliche_logit_bias: float
    max_new_tokens: int = 300
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DECODING_PRESETS: tuple[DecodingPreset, ...] = (
    DecodingPreset(
        name="base_raw",
        model_id="Qwen/Qwen3-4B-Base",
        mode="base",
        temperature=0.85,
        top_p=0.95,
        min_p=0.06,
        repetition_penalty=1.05,
        cliche_logit_bias=0.0,
    ),
    DecodingPreset(
        name="instruct_default",
        model_id="Qwen/Qwen3-4B",
        mode="instruct",
        temperature=0.70,
        top_p=0.90,
        min_p=None,
        repetition_penalty=1.00,
        cliche_logit_bias=0.0,
    ),
    DecodingPreset(
        name="instruct_min_p",
        model_id="Qwen/Qwen3-4B",
        mode="instruct",
        temperature=1.10,
        top_p=1.00,
        min_p=0.08,
        repetition_penalty=1.08,
        cliche_logit_bias=0.0,
    ),
    DecodingPreset(
        name="instruct_logit_clamp",
        model_id="Qwen/Qwen3-4B",
        mode="instruct",
        temperature=1.05,
        top_p=1.00,
        min_p=0.08,
        repetition_penalty=1.08,
        cliche_logit_bias=-3.0,
    ),
)


def build_cliche_bias_map(
    tokenizer: Any,
    *,
    penalty: float = -3.0,
    terms: tuple[str, ...] = CLICHE_BIAS_TERMS,
    min_alpha_chars: int = 4,
) -> dict[int, float]:
    """Map RLHF cliche BPE token IDs (all 4 case/leading-space variants) to a logit penalty.

    Safety guard: only penalizes tokens whose decoded surface form has at least
    `min_alpha_chars` alphabetic characters so short subwords (like "in" or "re")
    are never damaged.
    """
    if penalty == 0.0:
        return {}

    bias_map: dict[int, float] = {}
    for term in terms:
        variants = (
            term.lower(),
            f" {term.lower()}",
            term.capitalize(),
            f" {term.capitalize()}",
        )
        for surface in variants:
            token_ids = tokenizer.encode(surface, add_special_tokens=False)
            if not token_ids:
                continue
            lead_id = int(token_ids[0])
            decoded = tokenizer.decode([lead_id])
            alpha_len = sum(1 for ch in decoded if ch.isalpha())
            if alpha_len >= min_alpha_chars:
                bias_map[lead_id] = float(penalty)

    return bias_map


def make_logit_bias_processor(bias_map: dict[int, float]) -> Any:
    """Build a Hugging Face LogitsProcessor applying additive logit bias before Softmax."""
    from transformers import LogitsProcessor

    class ClicheLogitBiasProcessor(LogitsProcessor):
        def __init__(self, penalties: dict[int, float]) -> None:
            self.penalties = penalties

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            for token_id, bias in self.penalties.items():
                if 0 <= token_id < scores.shape[-1]:
                    scores[:, token_id] = scores[:, token_id] + bias
            return scores

    return ClicheLogitBiasProcessor(bias_map)
