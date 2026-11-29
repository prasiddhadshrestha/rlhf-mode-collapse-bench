"""Cross-Entropy Loss, Perplexity, and Next-Token Entropy probing utilities.

The pure-math core (compute_logprob_metrics_pure) runs on plain Python lists with zero
PyTorch dependency so it is 100% unit-testable on any CPU laptop. The Hugging Face
wrapper (score_text_with_model) runs on GPU/CPU when the [ml] extra is installed.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TokenProbSummary:
    """Token-level probability diagnostics measuring surprise and entropy collapse."""

    doc_id: str
    model_id: str
    token_count: int
    mean_cross_entropy: float
    perplexity: float
    mean_next_token_entropy: float
    logprob_std: float
    top1_prob_mean: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _log_softmax_row(logits: Sequence[float]) -> list[float]:
    """Numerically stable log-softmax using the log-sum-exp shift trick."""
    if not logits:
        raise ValueError("logits row must not be empty")
    max_logit = max(logits)
    shifted = [val - max_logit for val in logits]
    log_denom = math.log(sum(math.exp(val) for val in shifted))
    return [val - log_denom for val in shifted]


def compute_logprob_metrics_pure(
    logits_per_step: Sequence[Sequence[float]],
    target_token_ids: Sequence[int],
    *,
    doc_id: str = "inline",
    model_id: str = "pure_math",
) -> TokenProbSummary:
    """Compute Cross-Entropy, Perplexity, and Shannon Entropy from raw next-token logits.

    Plain English:
    - Cross-Entropy = average of -ln(p_actual). Lower means less surprised by the text.
    - Perplexity = exp(Cross-Entropy). Effective number of equally likely choices per word.
    - Next-Token Entropy = -sum(p * ln(p)) across the whole vocabulary at each step.
      Lower entropy on Instruct vs. Base directly measures RLHF mode collapse.
    - Log-Prob Std = how much the model's surprise swings from token to token.
    """
    if len(logits_per_step) != len(target_token_ids):
        raise ValueError("logits_per_step and target_token_ids must have the same length")
    if not target_token_ids:
        raise ValueError("target_token_ids must not be empty")

    nll_values: list[float] = []
    entropies: list[float] = []
    top1_probs: list[float] = []

    for step_logits, target_id in zip(logits_per_step, target_token_ids, strict=True):
        if target_id < 0 or target_id >= len(step_logits):
            raise IndexError(
                f"target_id {target_id} out of range for vocab size {len(step_logits)}"
            )
        log_probs = _log_softmax_row(step_logits)
        probs = [math.exp(lp) for lp in log_probs]

        target_logp = log_probs[target_id]
        nll_values.append(-target_logp)
        top1_probs.append(max(probs))

        # Shannon entropy in nats: -sum(p * ln(p))
        entropy = -sum(p * lp for p, lp in zip(probs, log_probs, strict=True) if p > 0.0)
        entropies.append(entropy)

    mean_ce = statistics.fmean(nll_values)
    ppl = math.exp(min(mean_ce, 50.0))
    mean_ent = statistics.fmean(entropies)
    lp_std = statistics.pstdev(nll_values) if len(nll_values) >= 2 else 0.0
    mean_top1 = statistics.fmean(top1_probs)

    return TokenProbSummary(
        doc_id=doc_id,
        model_id=model_id,
        token_count=len(target_token_ids),
        mean_cross_entropy=round(mean_ce, 4),
        perplexity=round(ppl, 4),
        mean_next_token_entropy=round(mean_ent, 4),
        logprob_std=round(lp_std, 4),
        top1_prob_mean=round(mean_top1, 4),
    )


def score_text_with_model(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    doc_id: str,
    model_id: str,
    max_length: int = 1024,
) -> TokenProbSummary:
    """Compute exact token-level Perplexity & Entropy using a Hugging Face causal LM.

    Requires torch (installed via `uv sync --extra ml` on Kaggle/Colab GPU).
    """
    import torch
    import torch.nn.functional as F

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    device = next(model.parameters()).device
    input_ids = encoded["input_ids"].to(device)
    if input_ids.shape[1] < 2:
        raise ValueError(f"Document {doc_id} has fewer than 2 tokens after tokenization.")

    with torch.no_grad():
        outputs = model(input_ids=input_ids)
        # Shift by 1: logits at step t predict token at step t+1
        shift_logits = outputs.logits[:, :-1, :].float()
        shift_labels = input_ids[:, 1:]

        log_probs = F.log_softmax(shift_logits, dim=-1)
        probs = log_probs.exp()

        # Gather log p(actual_next_token)
        target_logp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
        nll = (-target_logp).squeeze(0)

        # Next-token Shannon entropy in nats at every position
        entropy = -(probs * log_probs).sum(dim=-1).squeeze(0)
        top1 = probs.max(dim=-1).values.squeeze(0)

        mean_ce = float(nll.mean().item())
        ppl = math.exp(min(mean_ce, 50.0))
        mean_ent = float(entropy.mean().item())
        lp_std = float(nll.std(unbiased=False).item()) if nll.numel() >= 2 else 0.0
        mean_top1 = float(top1.mean().item())

    return TokenProbSummary(
        doc_id=doc_id,
        model_id=model_id,
        token_count=int(nll.numel()),
        mean_cross_entropy=round(mean_ce, 4),
        perplexity=round(ppl, 4),
        mean_next_token_entropy=round(mean_ent, 4),
        logprob_std=round(lp_std, 4),
        top1_prob_mean=round(mean_top1, 4),
    )


def inspect_next_token_top_k(
    model: Any,
    tokenizer: Any,
    prefix: str,
    *,
    top_k: int = 10,
    temperature: float = 1.0,
) -> list[dict[str, Any]]:
    """Return top-K next-token candidates and probabilities for a given text prefix.

    Also powers the interactive next-token slider widget telemetry for prasiddha.dev.
    """
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    input_ids = tokenizer(prefix, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, -1, :].float()
        scaled = logits / max(temperature, 1e-4)
        probs = F.softmax(scaled, dim=-1)
        values, indices = torch.topk(probs, k=top_k)

    rows: list[dict[str, Any]] = []
    for prob, idx in zip(values.tolist(), indices.tolist(), strict=True):
        rows.append(
            {
                "token_id": int(idx),
                "token_text": tokenizer.decode([idx]),
                "logit": round(float(logits[idx].item()), 4),
                "prob": round(float(prob), 6),
            }
        )
    return rows
