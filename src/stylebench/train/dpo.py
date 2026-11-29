"""QLoRA + On-Policy Direct Preference Optimization (DPO) training utilities."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainExample:
    """Single disjoint human writing example used to build On-Policy DPO pairs."""

    id: str
    topic: str
    prompt: str
    chosen: str


@dataclass(frozen=True)
class DPOHyperParams:
    """Compact, reproducible QLoRA + DPO configuration sized for a 24 GB L4 GPU."""

    model_id: str = "Qwen/Qwen3-4B"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    beta: float = 0.1
    rpo_alpha: float = 0.25
    learning_rate: float = 5e-5
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_length: int = 768
    max_prompt_length: int = 256
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_train_records(path: Path) -> list[TrainExample]:
    """Load and validate disjoint Module 3 training examples."""
    records: list[TrainExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            for key in ("id", "topic", "prompt", "chosen"):
                if key not in payload:
                    raise ValueError(f"Missing required field '{key}' at {path}:{line_num}")
            records.append(
                TrainExample(
                    id=str(payload["id"]),
                    topic=str(payload["topic"]),
                    prompt=str(payload["prompt"]),
                    chosen=str(payload["chosen"]),
                )
            )
    if not records:
        raise ValueError(f"Training file is empty: {path}")
    return records


def build_on_policy_dpo_pairs(
    model: Any,
    tokenizer: Any,
    train_records: list[TrainExample],
    *,
    max_new_tokens: int = 260,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Generate live rejected completions directly from Qwen3-4B (On-Policy DPO)."""
    import torch

    torch.manual_seed(seed)
    device = next(model.parameters()).device
    pairs: list[dict[str, str]] = []

    for idx, rec in enumerate(train_records, start=1):
        print(f"[on_policy_dpo_gen] ({idx}/{len(train_records)}) {rec.id}...", flush=True)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a thoughtful essayist. Respond with plain prose paragraphs only."
                ),
            },
            {"role": "user", "content": rec.prompt},
        ]
        formatted_prompt = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        encoded = tokenizer(formatted_prompt, return_tensors="pt").to(device)
        prompt_len = encoded["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
        rejected_text = tokenizer.decode(
            output_ids[0][prompt_len:],
            skip_special_tokens=True,
        ).strip()

        pairs.append(
            {
                "id": rec.id,
                "topic": rec.topic,
                "prompt": formatted_prompt,
                "chosen": rec.chosen,
                "rejected": rejected_text,
            }
        )

    return pairs


def train_qlora_dpo(
    pairs: list[dict[str, str]],
    output_dir: Path,
    hparams: DPOHyperParams | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Train a 4-bit QLoRA adapter with TRL DPOTrainer + KL leash (`beta`) + RPO anchor."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    cfg = hparams or DPOHyperParams()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Hardware native bf16 requires Ampere+ (CUDA compute capability >= 8.0); T4 is 7.5.
    # On T4, run 4-bit NF4 weights with pure fp32 compute (bf16=False, fp16=False) to bypass
    # PyTorch fp16 GradScaler and bfloat16 kernel incompatibilities completely (~7.5 GB VRAM).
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
        "logging_steps": 1,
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

    dpo_args = DPOConfig(**dpo_kwargs)

    trainer = DPOTrainer(
        model=model,
        args=dpo_args,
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
    trainable_params = sum(p.numel() for p in trained_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trained_model.parameters())

    # Disable training hooks and free optimizer/trainer VRAM before evaluation generation.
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
        "hparams": cfg.to_dict(),
        "train_pairs": len(pairs),
        "train_loss": round(float(train_result.training_loss), 4),
        "train_elapsed_sec": round(elapsed, 2),
        "peak_train_vram_mb": round(peak_vram_mb, 1),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 3),
    }
    return trained_model, tokenizer, stats
