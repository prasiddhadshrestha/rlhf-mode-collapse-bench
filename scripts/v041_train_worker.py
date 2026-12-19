"""Subprocess-isolated GRPO training worker for v0.4.1 (one run = 200 steps, Drive-resumable).

Runs in its own Python process so 100% of CUDA/vLLM memory is returned to the OS on exit.
Logs every training rollout and reward to train_rollouts.jsonl.gz, saves LoRA adapters at
steps 50/100/150/200, and resumes cleanly from the latest checkpoint if interrupted.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import json
import random
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from stylebench.grpo_rewards import (
    format_gsm8k_base_prompt,
    gsm8k_coinflip_rewards,
    gsm8k_lenient_correctness_rewards,
)

MODEL_ID = "Qwen/Qwen3-1.7B-Base"
STOP_STRINGS = ["\nQuestion:"]


def _extract_texts(completions: list[Any]) -> list[str]:
    out: list[str] = []
    for c in completions:
        if isinstance(c, list) and c and isinstance(c[0], dict):
            out.append(str(c[0].get("content", "")))
        else:
            out.append(str(c))
    return out


def _latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.exists():
        return None
    ckpts = []
    for p in ckpt_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
                ckpts.append((step, p))
            except ValueError:
                continue
    return max(ckpts, key=lambda x: x[0])[1] if ckpts else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reward-mode", choices=["lenient", "coinflip"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--filtered-ids-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.out_dir / args.run_id
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    done_marker = run_dir / "train_complete.json"
    if done_marker.exists() and (ckpt_dir / f"checkpoint-{args.max_steps}").exists():
        print(f"[SKIP] {args.run_id}: training already complete at step {args.max_steps}.")
        return

    filter_data = json.loads(args.filtered_ids_json.read_text(encoding="utf-8"))
    kept_ids = [int(i) for i in filter_data["kept_indices"]]
    gsm8k_train = load_dataset("openai/gsm8k", "main", split="train")
    train_ds = gsm8k_train.select(kept_ids).shuffle(seed=args.seed)
    grpo_ds = train_ds.map(
        lambda row: {
            "prompt": format_gsm8k_base_prompt(row["question"]),
            "gold_answer": row["answer"],
        },
        remove_columns=train_ds.column_names,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    rollouts_path = run_dir / "train_rollouts.jsonl.gz"
    coin_rng = random.Random(args.seed + 99991)
    call_state = {"calls": 0, "total_completions": 0, "stop_violations": 0}

    def reward_fn(
        completions: list[Any],
        prompts: list[str],
        gold_answer: list[str],
        **kwargs: Any,
    ) -> list[float]:
        texts = _extract_texts(completions)
        if args.reward_mode == "lenient":
            rewards = gsm8k_lenient_correctness_rewards(texts, gold_answer)
        else:
            rewards = gsm8k_coinflip_rewards(texts, rng=coin_rng)
        call_state["calls"] += 1
        call_state["total_completions"] += len(texts)
        call_state["stop_violations"] += sum(1 for t in texts if "\nQuestion:" in t)
        # Append rollouts + rewards immediately so resume/crash never loses data
        with gzip.open(rollouts_path, "at", encoding="utf-8") as f:
            for p_txt, c_txt, g_txt, r_val in zip(
                prompts, texts, gold_answer, rewards, strict=True
            ):
                f.write(
                    json.dumps(
                        {
                            "call": call_state["calls"],
                            "prompt_head": p_txt[:120],
                            "completion": c_txt,
                            "gold": g_txt,
                            "reward": r_val,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return rewards

    cfg_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    required_cfg: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "max_steps": args.max_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "logging_steps": 5,
        "learning_rate": args.lr,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 16,
        "num_generations": 8,
        "temperature": 0.8,
        "top_p": 0.95,
        "bf16": True,
        "seed": args.seed,
        "report_to": "none",
        "max_completion_length": 512,
        "beta": args.beta,
        "loss_type": "dapo",
        "scale_rewards": "group",
        "mask_truncated_completions": True,
        "use_vllm": True,
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": 0.35,
        "vllm_importance_sampling_correction": False,
        "generation_kwargs": {"stop": STOP_STRINGS},
    }
    missing = sorted(set(required_cfg.keys()) - cfg_params)
    assert not missing, f"GRPOConfig missing required prereg keys: {missing}"

    grpo_args = GRPOConfig(**required_cfg)
    trainer = GRPOTrainer(
        model=base_model,
        reward_funcs=[reward_fn],
        args=grpo_args,
        train_dataset=grpo_ds,
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )

    gpu_samples: list[tuple[float, float]] = []
    stop_evt = threading.Event()

    def _poll() -> None:
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
                u_s, m_s = [x.strip() for x in out.splitlines()[0].split(",")]
                gpu_samples.append((float(u_s), float(m_s)))
            except Exception:
                pass
            stop_evt.wait(5.0)

    resume_ckpt = _latest_checkpoint(ckpt_dir)
    print(
        f"=== Starting {args.run_id} (mode={args.reward_mode}, seed={args.seed}, "
        f"resume={resume_ckpt}) ==="
    )
    poller = threading.Thread(target=_poll, daemon=True)
    t0 = time.perf_counter()
    poller.start()
    try:
        trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt else None)
    finally:
        stop_evt.set()
        poller.join(timeout=5.0)

    elapsed = time.perf_counter() - t0
    log_hist = list(trainer.state.log_history)
    (run_dir / "log_history.json").write_text(json.dumps(log_hist, indent=2), encoding="utf-8")

    gpu_u = [u for u, _ in gpu_samples]
    gpu_m = [m for _, m in gpu_samples]
    rollouts_sha = (
        hashlib.sha256(rollouts_path.read_bytes()).hexdigest() if rollouts_path.exists() else None
    )
    meta = {
        "run_id": args.run_id,
        "reward_mode": args.reward_mode,
        "seed": args.seed,
        "model_id": MODEL_ID,
        "resumed_from": str(resume_ckpt) if resume_ckpt else None,
        "gsm8k_train_fingerprint": getattr(gsm8k_train, "_fingerprint", "unknown"),
        "elapsed_sec": round(elapsed, 2),
        "call_state": call_state,
        "rollouts_sha256": rollouts_sha,
        "gpu_telemetry": {
            "samples": len(gpu_samples),
            "mean_gpu_util_pct": round(statistics.fmean(gpu_u), 1) if gpu_u else None,
            "p50_gpu_util_pct": round(statistics.median(gpu_u), 1) if gpu_u else None,
            "peak_mem_mb": round(max(gpu_m), 1) if gpu_m else None,
        },
        "config": {k: str(v) for k, v in required_cfg.items() if k != "output_dir"},
    }
    done_marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Finished {args.run_id} in {elapsed / 60:.1f} min | {call_state} ===")


if __name__ == "__main__":
    main()
