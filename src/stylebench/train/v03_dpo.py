"""Stage 3: 4-way DPO ablation (Standard, Entropy-only, Cliche-only, Combined) + pair audit."""

from __future__ import annotations

import gc
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from stylebench.metrics import analyze_text
from stylebench.probe.decoding import build_cliche_bias_map
from stylebench.train.dpo import DPOHyperParams


@dataclass(frozen=True)
class Stage3DPOConfig:
    """Ablation configuration isolating entropy-floor and cliche-token regularizers."""

    name: str
    lambda_ent: float = 0.0
    # WHY: 2.20 nats sits between RLHF-collapsed (~1.98) and natural human cadence.
    entropy_target_nats: float = 2.20
    lambda_cliche: float = 0.0
    # WHY: 200 style pairs / 0.70 style_ratio = 286 total (~86 GSM8K replay pairs = 30%).
    total_pairs: int = 286
    style_ratio: float = 0.70

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def stage3_ablation_configs() -> list[Stage3DPOConfig]:
    """Return the exact 4-condition ablation matrix for Stage 3."""
    return [
        Stage3DPOConfig(name="dpo_286_standard", lambda_ent=0.0, lambda_cliche=0.0),
        Stage3DPOConfig(name="dpo_286_entropy_only", lambda_ent=0.15, lambda_cliche=0.0),
        Stage3DPOConfig(name="dpo_286_cliche_only", lambda_ent=0.0, lambda_cliche=0.50),
        Stage3DPOConfig(name="dpo_286_combined", lambda_ent=0.15, lambda_cliche=0.50),
    ]


def entropy_hinge_scalar(mean_entropy: float, target_nats: float, lambda_ent: float) -> float:
    """Pure-Python reference for the one-sided entropy-floor hinge penalty."""
    if lambda_ent <= 0.0:
        return 0.0
    # WHY: One-sided hinge only penalizes entropy below target_nats; extra variety is free.
    return float(lambda_ent * max(0.0, target_nats - mean_entropy))


def build_stage3_generated_pair_audit(
    style_pairs: list[dict[str, str]],
    *,
    seed: int = 42,
    sample_size: int = 30,
) -> dict[str, Any]:
    """Audit 30 randomly selected on-policy (chosen, rejected) style pairs before DPO."""
    if len(style_pairs) < sample_size:
        raise ValueError(f"Need at least {sample_size} style pairs, got {len(style_pairs)}.")
    rng = random.Random(seed)
    sampled = rng.sample(style_pairs, k=sample_size)

    flags = {
        "empty_or_short_rejected_under_50_words": 0,
        "identical_chosen_and_rejected": 0,
        "chosen_more_cliches_than_rejected": 0,
    }
    rows: list[dict[str, Any]] = []
    for pair in sampled:
        chosen = pair["chosen"].strip()
        rejected = pair["rejected"].strip()
        c_metrics = analyze_text(chosen, doc_id=f"{pair['id']}_chosen")
        r_metrics = analyze_text(rejected, doc_id=f"{pair['id']}_rejected")
        if r_metrics.word_count < 50:
            flags["empty_or_short_rejected_under_50_words"] += 1
        if chosen == rejected:
            flags["identical_chosen_and_rejected"] += 1
        if c_metrics.cliche_per_1k_words > r_metrics.cliche_per_1k_words:
            flags["chosen_more_cliches_than_rejected"] += 1

        rows.append(
            {
                "id": pair["id"],
                "topic": pair.get("topic", ""),
                "chosen_words": c_metrics.word_count,
                "rejected_words": r_metrics.word_count,
                "chosen_cliche_per_1k": c_metrics.cliche_per_1k_words,
                "rejected_cliche_per_1k": r_metrics.cliche_per_1k_words,
                "chosen_burstiness": c_metrics.cv_burstiness,
                "rejected_burstiness": r_metrics.cv_burstiness,
                "chosen_preview": chosen[:220],
                "rejected_preview": rejected[:220],
            }
        )

    return {
        "seed": seed,
        "sample_size": sample_size,
        "total_pool": len(style_pairs),
        "flags": flags,
        "samples": rows,
    }


def compute_regularizer_loss(
    logits: Any,
    labels: Any,
    cliche_token_ids: list[int],
    *,
    entropy_target_nats: float,
    lambda_ent: float,
    lambda_cliche: float,
) -> tuple[Any, dict[str, float]]:
    """Compute one-sided Shannon entropy floor hinge and cliche token probability penalty."""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if int(valid_mask.sum().item()) == 0:
        zero = shift_logits.sum() * 0.0
        return zero, {"mean_entropy": 0.0, "ent_penalty": 0.0, "cliche_penalty": 0.0}

    valid_logits = shift_logits[valid_mask]
    log_probs = F.log_softmax(valid_logits, dim=-1)
    probs = log_probs.exp()
    token_entropy = -(probs * log_probs).sum(dim=-1)
    mean_entropy = token_entropy.mean()

    ent_penalty = logits.new_zeros((), dtype=torch.float32)
    if lambda_ent > 0.0:
        ent_penalty = lambda_ent * torch.clamp(entropy_target_nats - mean_entropy, min=0.0)

    cliche_penalty = logits.new_zeros((), dtype=torch.float32)
    if lambda_cliche > 0.0 and cliche_token_ids:
        idx_tensor = torch.tensor(cliche_token_ids, device=probs.device, dtype=torch.long)
        cliche_mass = probs.index_select(dim=-1, index=idx_tensor).sum(dim=-1).mean()
        cliche_penalty = lambda_cliche * cliche_mass

    total_reg = ent_penalty + cliche_penalty
    stats = {
        "mean_entropy": round(float(mean_entropy.detach().item()), 4),
        "ent_penalty": round(float(ent_penalty.detach().item()), 6),
        "cliche_penalty": round(float(cliche_penalty.detach().item()), 6),
    }
    return total_reg, stats


def verify_regularizer_gradients() -> dict[str, Any]:
    """Run an analytical gradient sanity check on synthetic logits before Stage 3 GPU training."""
    import torch

    vocab_size = 16
    cliche_ids = [2, 5]
    # Concentrated logits (low entropy < 2.20) putting high mass on token 2 (cliche)
    logits = torch.full((1, 4, vocab_size), -4.0, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        logits.data[:, :, 2] = 4.0
    labels = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    loss, stats = compute_regularizer_loss(
        logits,
        labels,
        cliche_ids,
        entropy_target_nats=2.20,
        lambda_ent=0.15,
        lambda_cliche=0.50,
    )
    loss.backward()
    grad = logits.grad
    if grad is None or bool(torch.isnan(grad).any().item()):
        raise RuntimeError("Regularizer gradient check failed: NaN or missing grad.")
    grad_norm = float(grad.norm().item())
    if grad_norm <= 0.0 or not math.isfinite(grad_norm):
        raise RuntimeError(f"Invalid regularizer grad_norm: {grad_norm}")

    # High-entropy logits (>= 2.20) with lambda_cliche=0 should yield 0 entropy penalty
    flat_logits = torch.zeros((1, 4, vocab_size), dtype=torch.float32, requires_grad=True)
    flat_loss, flat_stats = compute_regularizer_loss(
        flat_logits,
        labels,
        cliche_ids,
        entropy_target_nats=2.20,
        lambda_ent=0.15,
        lambda_cliche=0.0,
    )
    return {
        "low_ent_stats": stats,
        "low_ent_grad_norm": round(grad_norm, 6),
        "high_ent_penalty": flat_stats["ent_penalty"],
        "high_ent_loss": round(float(flat_loss.detach().item()), 6),
    }


def train_stage3_dpo(
    pairs: list[dict[str, str]],
    output_dir: Path,
    *,
    stage3_cfg: Stage3DPOConfig,
    hparams: DPOHyperParams | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Train 4-bit QLoRA DPO with optional Stage 3 entropy-floor and cliche regularizers."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    cfg = hparams or DPOHyperParams()
    output_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    if not use_bf16:
        for param in model.parameters():
            if param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float32)
        for buf in model.buffers():
            if buf.dtype == torch.bfloat16:
                buf.data = buf.data.to(torch.float32)

    cliche_token_ids = sorted(build_cliche_bias_map(tokenizer, penalty=-1.0).keys())
    train_dataset = Dataset.from_list(
        [{"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]} for p in pairs]
    )

    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "beta": cfg.beta,
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.num_train_epochs,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "bf16": use_bf16,
        "fp16": False,
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
        "seed": cfg.seed,
    }
    valid_fields = getattr(DPOConfig, "__dataclass_fields__", {})
    if "max_length" in valid_fields:
        dpo_kwargs["max_length"] = cfg.max_length if use_bf16 else min(cfg.max_length, 512)
    if "max_prompt_length" in valid_fields:
        dpo_kwargs["max_prompt_length"] = cfg.max_prompt_length
    if "rpo_alpha" in valid_fields:
        dpo_kwargs["rpo_alpha"] = cfg.rpo_alpha

    reg_steps_applied = 0

    class RegularizedDPOTrainer(DPOTrainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: int | None = None,
        ) -> Any:
            nonlocal reg_steps_applied
            base_out = super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
            if stage3_cfg.lambda_ent <= 0.0 and stage3_cfg.lambda_cliche <= 0.0:
                return base_out

            loss_val, outputs = base_out if return_outputs else (base_out, None)
            chosen_ids = inputs.get("chosen_input_ids")
            chosen_mask = inputs.get("chosen_attention_mask")
            chosen_labels = inputs.get("chosen_labels")
            prompt_ids = inputs.get("prompt_input_ids")
            prompt_mask = inputs.get("prompt_attention_mask")

            if "input_ids" in inputs and "completion_mask" in inputs:
                # TRL 1.19+ concatenates [chosen; rejected] along dim=0.
                all_ids = inputs["input_ids"]
                all_comp_mask = inputs["completion_mask"]
                all_attn_mask = inputs.get("attention_mask")
                chosen_ids = all_ids.chunk(2, dim=0)[0]
                chosen_comp_mask = all_comp_mask.chunk(2, dim=0)[0]
                chosen_attn = (
                    all_attn_mask.chunk(2, dim=0)[0] if all_attn_mask is not None else None
                )
                chosen_labels = chosen_ids.masked_fill(chosen_comp_mask == 0, -100)
                fwd = model(input_ids=chosen_ids, attention_mask=chosen_attn)
                reg_loss, _ = compute_regularizer_loss(
                    fwd.logits,
                    chosen_labels,
                    cliche_token_ids,
                    entropy_target_nats=stage3_cfg.entropy_target_nats,
                    lambda_ent=stage3_cfg.lambda_ent,
                    lambda_cliche=stage3_cfg.lambda_cliche,
                )
                loss_val = loss_val + reg_loss.to(loss_val.dtype)
                reg_steps_applied += 1
            elif chosen_ids is not None and chosen_labels is not None:
                fwd = model(input_ids=chosen_ids, attention_mask=chosen_mask)
                reg_loss, _ = compute_regularizer_loss(
                    fwd.logits,
                    chosen_labels,
                    cliche_token_ids,
                    entropy_target_nats=stage3_cfg.entropy_target_nats,
                    lambda_ent=stage3_cfg.lambda_ent,
                    lambda_cliche=stage3_cfg.lambda_cliche,
                )
                loss_val = loss_val + reg_loss.to(loss_val.dtype)
                reg_steps_applied += 1
            elif prompt_ids is not None and chosen_ids is not None:
                full_ids = torch.cat([prompt_ids, chosen_ids], dim=1)
                if prompt_mask is not None and chosen_mask is not None:
                    full_mask = torch.cat([prompt_mask, chosen_mask], dim=1)
                else:
                    full_mask = None
                prompt_ignore = torch.full_like(prompt_ids, -100)
                comp_labels = chosen_ids.clone()
                if chosen_mask is not None:
                    comp_labels = comp_labels.masked_fill(chosen_mask == 0, -100)
                full_labels = torch.cat([prompt_ignore, comp_labels], dim=1)
                fwd = model(input_ids=full_ids, attention_mask=full_mask)
                reg_loss, _ = compute_regularizer_loss(
                    fwd.logits,
                    full_labels,
                    cliche_token_ids,
                    entropy_target_nats=stage3_cfg.entropy_target_nats,
                    lambda_ent=stage3_cfg.lambda_ent,
                    lambda_cliche=stage3_cfg.lambda_cliche,
                )
                loss_val = loss_val + reg_loss.to(loss_val.dtype)
                reg_steps_applied += 1
            return (loss_val, outputs) if return_outputs else loss_val

    trainer = RegularizedDPOTrainer(
        model=model,
        args=DPOConfig(**dpo_kwargs),
        processing_class=tokenizer,
        train_dataset=train_dataset,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    )

    trained_model = trainer.model
    if hasattr(trained_model, "disable_input_require_grads"):
        trained_model.disable_input_require_grads()
    if hasattr(trained_model, "gradient_checkpointing_disable"):
        trained_model.gradient_checkpointing_disable()
    trained_model.config.use_cache = True
    trained_model.eval()

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats = {
        "condition": stage3_cfg.name,
        "stage3_cfg": stage3_cfg.to_dict(),
        "hparams": cfg.to_dict(),
        "cliche_token_id_count": len(cliche_token_ids),
        "train_pairs": len(pairs),
        "reg_steps_applied": reg_steps_applied,
        "train_loss": round(float(train_result.training_loss), 4),
        "train_elapsed_sec": round(elapsed, 2),
        "peak_train_vram_mb": round(peak_vram_mb, 1),
    }
    return trained_model, tokenizer, stats
