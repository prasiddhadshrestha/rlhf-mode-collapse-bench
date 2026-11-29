"""End-to-end Module 3 Memory Ladder shootout runner & Markdown report formatter."""

from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

from stylebench.benchmark import compare_corpora, load_jsonl
from stylebench.probe.perplexity import score_text_with_model
from stylebench.probe.prompts import BENCHMARK_PROMPTS, PromptSpec
from stylebench.schemas import DocumentRecord
from stylebench.train.dpo import (
    DPOHyperParams,
    build_on_policy_dpo_pairs,
    load_train_records,
    train_qlora_dpo,
)
from stylebench.train.reasoning_eval import REASONING_QUESTIONS, score_reasoning_batch
from stylebench.train.ttt import InPlaceTTTAdapter, InPlaceTTTConfig


def _load_bf16_model(model_id: str) -> tuple[Any, Any]:
    """Load Qwen3-4B in bf16 on Ampere+ (cc >= 8.0) or auto-fallback to fp16 on T4 (7.5)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[loader] Loading {model_id} in {dtype} (native_bf16={use_bf16})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def _release_gpu(model: Any) -> None:
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _evaluate_tier(
    model: Any,
    tokenizer: Any,
    *,
    tier_name: str,
    human_heldout: list[DocumentRecord],
    prompts: tuple[PromptSpec, ...] = BENCHMARK_PROMPTS,
    system_prompt: str = (
        "You are a thoughtful essayist. Respond with plain prose paragraphs only."
    ),
    adapt_sec: float = 0.0,
    extra_meta: dict[str, Any] | None = None,
    max_new_tokens: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate one Memory Ladder tier on held-out essays, Perplexity, and Reasoning IQ."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    device = next(model.parameters()).device

    # 1. Held-out human essay Perplexity & Next-Token Entropy
    ppl_rows = [
        score_text_with_model(
            model,
            tokenizer,
            rec.text,
            doc_id=rec.id,
            model_id=tier_name,
        ).to_dict()
        for rec in human_heldout
    ]
    mean_ppl = round(statistics.fmean(r["perplexity"] for r in ppl_rows), 2)
    mean_ent = round(statistics.fmean(r["mean_next_token_entropy"] for r in ppl_rows), 4)

    # 2. Generate on the exact same 10 held-out Module 2 essay prompts
    generated: list[DocumentRecord] = []
    total_tokens = 0
    t0 = time.perf_counter()

    for idx, spec in enumerate(prompts, start=1):
        print(f"[{tier_name}] essay ({idx}/{len(prompts)}) {spec.id}...", flush=True)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": spec.instruct_prompt},
        ]
        prompt_text = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        encoded = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_len = encoded["input_ids"].shape[1]

        with torch.no_grad():
            out_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.75,
                top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_toks = out_ids[0][prompt_len:]
        total_tokens += int(new_toks.numel())
        text = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
        generated.append(
            DocumentRecord(
                id=f"{tier_name}_{spec.id}",
                topic=spec.topic,
                author_group=tier_name,
                text=text,
            )
        )

    elapsed = max(time.perf_counter() - t0, 1e-6)
    tok_per_sec = round(total_tokens / elapsed, 2)

    # 3. 10-question Reasoning IQ retention guard (greedy decoding for deterministic grading)
    reasoning_responses: dict[str, str] = {}
    for q in REASONING_QUESTIONS:
        messages = [
            {"role": "system", "content": "Answer concisely and follow formatting exactly."},
            {"role": "user", "content": q.prompt},
        ]
        prompt_text = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        encoded = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_len = encoded["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **encoded,
                max_new_tokens=24,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        reasoning_responses[q.id] = tokenizer.decode(
            out_ids[0][prompt_len:],
            skip_special_tokens=True,
        ).strip()

    reasoning_score = score_reasoning_batch(reasoning_responses)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    stylometry = compare_corpora(human_heldout, generated)

    return {
        "tier": tier_name,
        "adapt_sec": round(adapt_sec, 2),
        "heldout_perplexity": mean_ppl,
        "heldout_entropy_nats": mean_ent,
        "reasoning": reasoning_score,
        "telemetry": {
            "total_new_tokens": total_tokens,
            "gen_elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": tok_per_sec,
            "peak_vram_mb": peak_vram_mb,
        },
        "extra_meta": extra_meta or {},
        "stylometry": stylometry.to_dict(),
        "samples": [{"id": r.id, "topic": r.topic, "text": r.text} for r in generated],
    }


def run_memory_ladder_shootout(
    *,
    human_heldout_jsonl: Path,
    train_disjoint_jsonl: Path,
    out_dir: Path,
    model_id: str = "Qwen/Qwen3-4B",
    ttt_config: InPlaceTTTConfig | None = None,
    dpo_hparams: DPOHyperParams | None = None,
) -> dict[str, Any]:
    """Run the full 4-tier Memory Ladder comparison on a single 24 GB L4 GPU."""
    human_heldout = load_jsonl(human_heldout_jsonl)
    train_records = load_train_records(train_disjoint_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick 2 rich disjoint human paragraphs as the exact shared style reference for
    # both Tier 1 (Context Prompting) and Tier 2 (In-Place-TTT Fast Weights).
    style_refs = [train_records[0].chosen, train_records[2].chosen]
    context_system_prompt = (
        "Adopt the exact sentence-length rhythm, candid directness, and concrete prose style "
        "of the two reference excerpts below. Avoid generic AI transition phrases and flat "
        "uniform sentence cadence. Output plain prose paragraphs only.\n\n"
        f"Reference Excerpt 1:\n{style_refs[0]}\n\n"
        f"Reference Excerpt 2:\n{style_refs[1]}"
    )

    tiers: dict[str, Any] = {}
    phase_a_ckpt = out_dir / "module3_phase_a_checkpoint.json"
    pairs_path = out_dir / "module3_dpo_pairs.jsonl"

    if phase_a_ckpt.exists() and pairs_path.exists():
        print(
            f"[resume] Reusing Phase A checkpoint ({phase_a_ckpt.name}) "
            f"and DPO pairs ({pairs_path.name}). Jumping straight to Phase B!",
            flush=True,
        )
        tiers = json.loads(phase_a_ckpt.read_text(encoding="utf-8"))
        dpo_pairs = [
            json.loads(line)
            for line in pairs_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        # Phase A: Load Qwen3-4B for Baseline, Context Prompting, TTT, & On-Policy Gen
        model, tokenizer = _load_bf16_model(model_id)
        try:
            tiers["instruct_baseline"] = _evaluate_tier(
                model,
                tokenizer,
                tier_name="instruct_baseline",
                human_heldout=human_heldout,
            )

            tiers["context_prompting_kv"] = _evaluate_tier(
                model,
                tokenizer,
                tier_name="context_prompting_kv",
                human_heldout=human_heldout,
                system_prompt=context_system_prompt,
            )

            # Tier 2: In-Place-TTT Fast Weights on sparse MLP down_proj layers
            ttt_adapter = InPlaceTTTAdapter(model, config=ttt_config)
            t_adapt_start = time.perf_counter()
            ttt_stats = ttt_adapter.adapt(tokenizer, style_refs)
            ttt_adapt_sec = time.perf_counter() - t_adapt_start
            try:
                tiers["in_place_ttt_fast_weights"] = _evaluate_tier(
                    model,
                    tokenizer,
                    tier_name="in_place_ttt_fast_weights",
                    human_heldout=human_heldout,
                    adapt_sec=ttt_adapt_sec,
                    extra_meta=ttt_stats,
                )
            finally:
                ttt_adapter.restore()

            # Reuse cached On-Policy DPO pairs if already generated on disk, else generate live.
            if pairs_path.exists():
                print(f"[on_policy_dpo_gen] Reusing cached pairs from {pairs_path}", flush=True)
                dpo_pairs = [
                    json.loads(line)
                    for line in pairs_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            else:
                dpo_pairs = build_on_policy_dpo_pairs(model, tokenizer, train_records)
                with pairs_path.open("w", encoding="utf-8", newline="\n") as handle:
                    for pair in dpo_pairs:
                        handle.write(json.dumps(pair, ensure_ascii=True) + "\n")
        finally:
            _release_gpu(model)

        # Checkpoint Phase A tiers to disk before starting Phase B QLoRA+DPO training.
        phase_a_ckpt.write_text(json.dumps(tiers, indent=2) + "\n", encoding="utf-8")

    # Phase B: Train 4-bit QLoRA + On-Policy DPO and evaluate on the exact same 10 held-out prompts
    dpo_model, dpo_tok, dpo_stats = train_qlora_dpo(
        dpo_pairs,
        output_dir=out_dir / "qlora_dpo_run",
        hparams=dpo_hparams or DPOHyperParams(model_id=model_id),
    )
    try:
        tiers["qlora_dpo_slow_weights"] = _evaluate_tier(
            dpo_model,
            dpo_tok,
            tier_name="qlora_dpo_slow_weights",
            human_heldout=human_heldout,
            adapt_sec=float(dpo_stats["train_elapsed_sec"]),
            extra_meta=dpo_stats,
        )
    finally:
        _release_gpu(dpo_model)

    bundle = {
        "model_id": model_id,
        "heldout_doc_count": len(human_heldout),
        "train_pair_count": len(train_records),
        "tiers": tiers,
    }
    md_text = format_module3_markdown(bundle)
    (out_dir / "module3_memory_ladder.json").write_text(
        json.dumps(bundle, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "module3_memory_ladder.md").write_text(md_text + "\n", encoding="utf-8")
    return bundle


def format_module3_markdown(bundle: dict[str, Any]) -> str:
    """Format the Memory Ladder Shootout results as a crisp Markdown comparison table."""
    lines = [
        f"# Module 3 Memory Ladder Shootout: `{bundle.get('model_id', 'Qwen/Qwen3-4B')}`",
        "",
        (
            "| Tier | `cv_burstiness` | `cliche/1k` | `mattr_50` | "
            "Held-Out PPL | Entropy | IQ (/10) | Adapt (s) | `tok/s` | VRAM (MB) |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tiers = bundle.get("tiers", {})
    if tiers:
        first = next(iter(tiers.values()))
        by_m = {row["metric"]: row for row in first["stylometry"]["comparisons"]}
        lines.append(
            f"| `human_public_domain` (ref) | {by_m['cv_burstiness']['human_mean']:.3f} "
            f"| {by_m['cliche_per_1k_words']['human_mean']:.2f} "
            f"| {by_m['mattr_50']['human_mean']:.3f} "
            "| n/a | n/a | n/a | n/a | n/a | n/a |"
        )

    for tier_name, data in tiers.items():
        by_m = {row["metric"]: row for row in data["stylometry"]["comparisons"]}
        tel = data["telemetry"]
        iq = data["reasoning"]
        lines.append(
            f"| `{tier_name}` | {by_m['cv_burstiness']['ai_mean']:.3f} "
            f"| {by_m['cliche_per_1k_words']['ai_mean']:.2f} "
            f"| {by_m['mattr_50']['ai_mean']:.3f} "
            f"| {data['heldout_perplexity']:.2f} "
            f"| {data['heldout_entropy_nats']:.4f} "
            f"| {iq['correct']}/{iq['total']} "
            f"| {data['adapt_sec']:.1f} "
            f"| {tel['tokens_per_sec']:.1f} "
            f"| {tel['peak_vram_mb']:.0f} |"
        )
    return "\n".join(lines)
