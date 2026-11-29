"""End-to-end Module 2 GPU runner and Markdown telemetry formatter."""

from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

from stylebench.benchmark import compare_corpora, load_jsonl
from stylebench.probe.decoding import (
    DECODING_PRESETS,
    DecodingPreset,
    build_cliche_bias_map,
    make_logit_bias_processor,
)
from stylebench.probe.perplexity import inspect_next_token_top_k, score_text_with_model
from stylebench.probe.prompts import BENCHMARK_PROMPTS, PromptSpec
from stylebench.schemas import DocumentRecord

WIDGET_PREFIX = (
    "When a writer spends twenty minutes polishing an opening paragraph, "
    "the real temptation is to sound impressive rather than honest."
)


def load_4bit_model(model_id: str) -> tuple[Any, Any]:
    """Load a 4B causal LM in 4-bit NF4 quantization (fits cleanly on free 16 GB T4 GPUs)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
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


def run_perplexity_autopsy(
    model: Any,
    tokenizer: Any,
    model_id: str,
    human_records: list[DocumentRecord],
) -> dict[str, Any]:
    """Score human essays for Perplexity, Cross-Entropy, and Next-Token Entropy."""
    per_doc = [
        score_text_with_model(
            model,
            tokenizer,
            rec.text,
            doc_id=rec.id,
            model_id=model_id,
        ).to_dict()
        for rec in human_records
    ]
    top10_t1 = inspect_next_token_top_k(model, tokenizer, WIDGET_PREFIX, top_k=10, temperature=1.0)
    top10_t07 = inspect_next_token_top_k(model, tokenizer, WIDGET_PREFIX, top_k=10, temperature=0.7)

    return {
        "model_id": model_id,
        "doc_count": len(per_doc),
        "mean_cross_entropy": round(statistics.fmean(d["mean_cross_entropy"] for d in per_doc), 4),
        "mean_perplexity": round(statistics.fmean(d["perplexity"] for d in per_doc), 4),
        "mean_next_token_entropy": round(
            statistics.fmean(d["mean_next_token_entropy"] for d in per_doc),
            4,
        ),
        "mean_top1_prob": round(statistics.fmean(d["top1_prob_mean"] for d in per_doc), 4),
        "per_doc": per_doc,
        "widget_prefix": WIDGET_PREFIX,
        "top10_temp_1_0": top10_t1,
        "top10_temp_0_7": top10_t07,
    }


def _format_input_prompt(tokenizer: Any, preset: DecodingPreset, spec: PromptSpec) -> str:
    if preset.mode == "base":
        return spec.base_prefix

    messages = [
        {
            "role": "system",
            "content": "You are a thoughtful essayist. Respond with plain prose paragraphs only.",
        },
        {"role": "user", "content": spec.instruct_prompt},
    ]
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def run_decoding_preset(
    model: Any,
    tokenizer: Any,
    preset: DecodingPreset,
    human_records: list[DocumentRecord],
    prompts: tuple[PromptSpec, ...] = BENCHMARK_PROMPTS,
) -> dict[str, Any]:
    """Generate essays for one decoding preset and evaluate them with the Module 1 Ruler."""
    import torch
    from transformers import LogitsProcessorList

    torch.manual_seed(preset.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    bias_map = build_cliche_bias_map(tokenizer, penalty=preset.cliche_logit_bias)
    processors = LogitsProcessorList()
    if bias_map:
        processors.append(make_logit_bias_processor(bias_map))

    device = next(model.parameters()).device
    generated_records: list[DocumentRecord] = []
    total_new_tokens = 0
    start_time = time.perf_counter()

    for idx, spec in enumerate(prompts, start=1):
        print(f"[{preset.name}] ({idx}/{len(prompts)}) {spec.id}...", flush=True)
        prompt_text = _format_input_prompt(tokenizer, preset, spec)
        encoded = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_len = encoded["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": preset.max_new_tokens,
            "do_sample": True,
            "temperature": preset.temperature,
            "top_p": preset.top_p,
            "repetition_penalty": preset.repetition_penalty,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if preset.min_p is not None:
            gen_kwargs["min_p"] = preset.min_p
        if len(processors) > 0:
            gen_kwargs["logits_processor"] = processors

        with torch.no_grad():
            output_ids = model.generate(**encoded, **gen_kwargs)

        new_tokens = output_ids[0][prompt_len:]
        total_new_tokens += int(new_tokens.numel())
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if preset.mode == "base":
            # Keep the opening sentence prefix for base-model continuation coherence.
            full_text = spec.base_prefix.split("\n\n", 1)[-1] + completion
        else:
            full_text = completion

        generated_records.append(
            DocumentRecord(
                id=f"{preset.name}_{spec.id}",
                topic=spec.topic,
                author_group=preset.name,
                text=full_text,
                source={"model_id": preset.model_id, "preset": preset.name},
            )
        )

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    tok_per_sec = total_new_tokens / elapsed
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    )

    stylometry_report = compare_corpora(human_records, generated_records)

    return {
        "preset": preset.to_dict(),
        "penalized_token_count": len(bias_map),
        "telemetry": {
            "total_new_tokens": total_new_tokens,
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": round(tok_per_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
        },
        "stylometry": stylometry_report.to_dict(),
        "samples": [
            {"id": r.id, "topic": r.topic, "text": r.text} for r in generated_records
        ],
    }


def run_full_module2_suite(
    human_jsonl: Path,
    out_dir: Path,
    *,
    presets: tuple[DecodingPreset, ...] = DECODING_PRESETS,
    prompts: tuple[PromptSpec, ...] = BENCHMARK_PROMPTS,
) -> dict[str, Any]:
    """Execute the full Qwen3-4B Base vs. Instruct autopsy + 4-preset decoding sweep."""
    human_records = load_jsonl(human_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)

    autopsies: dict[str, Any] = {}
    preset_runs: dict[str, Any] = {}

    # Group presets by model_id so we load each 4B model into GPU VRAM only once.
    model_order: list[str] = []
    for preset in presets:
        if preset.model_id not in model_order:
            model_order.append(preset.model_id)

    for model_id in model_order:
        model, tokenizer = load_4bit_model(model_id)
        try:
            autopsies[model_id] = run_perplexity_autopsy(model, tokenizer, model_id, human_records)
            for preset in presets:
                if preset.model_id == model_id:
                    preset_runs[preset.name] = run_decoding_preset(
                        model,
                        tokenizer,
                        preset,
                        human_records,
                        prompts=prompts,
                    )
        finally:
            _release_gpu(model)

    bundle = {
        "human_corpus": str(human_jsonl),
        "human_doc_count": len(human_records),
        "autopsies": autopsies,
        "preset_runs": preset_runs,
    }

    md_text = format_module2_markdown(bundle)
    (out_dir / "module2_qwen3_results.json").write_text(
        json.dumps(bundle, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "module2_qwen3_results.md").write_text(md_text + "\n", encoding="utf-8")
    return bundle


def format_module2_markdown(bundle: dict[str, Any]) -> str:
    """Render Module 2 Base vs. Instruct autopsy & Decoding Physics tables in Markdown."""
    lines = [
        "# Module 2 Empirical Report: `Qwen3-4B-Base` vs. `Qwen3-4B` & Decoding Physics",
        "",
        "## 1. Probability & Entropy Autopsy on Public-Domain Human Prose",
        "",
        (
            "| Model | Mean Cross-Entropy | Mean Perplexity | "
            "Next-Token Entropy (nats) | Mean Top-1 Prob |"
        ),
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for model_id, stats in bundle.get("autopsies", {}).items():
        lines.append(
            f"| `{model_id}` | {stats['mean_cross_entropy']:.4f} | {stats['mean_perplexity']:.2f} "
            f"| {stats['mean_next_token_entropy']:.4f} | {stats['mean_top1_prob']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Zero-Training Decoding Physics Shootout (Module 1 Stylometry Ruler)",
            "",
            (
                "| Group / Preset | `cv_burstiness` | `cliche / 1k` | `triad / 1k` | "
                "`mattr_50` | `tok/s` | Peak VRAM (MB) |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    preset_runs = bundle.get("preset_runs", {})
    # Pull human reference row once from the first preset's comparison table.
    if preset_runs:
        first_run = next(iter(preset_runs.values()))
        by_m = {row["metric"]: row for row in first_run["stylometry"]["comparisons"]}
        lines.append(
            f"| `human_public_domain` (ref) | {by_m['cv_burstiness']['human_mean']:.3f} "
            f"| {by_m['cliche_per_1k_words']['human_mean']:.2f} "
            f"| {by_m['triad_per_1k_words']['human_mean']:.2f} "
            f"| {by_m['mattr_50']['human_mean']:.3f} | n/a | n/a |"
        )

    for name, run in preset_runs.items():
        by_m = {row["metric"]: row for row in run["stylometry"]["comparisons"]}
        tel = run["telemetry"]
        lines.append(
            f"| `{name}` | {by_m['cv_burstiness']['ai_mean']:.3f} "
            f"| {by_m['cliche_per_1k_words']['ai_mean']:.2f} "
            f"| {by_m['triad_per_1k_words']['ai_mean']:.2f} "
            f"| {by_m['mattr_50']['ai_mean']:.3f} "
            f"| {tel['tokens_per_sec']:.1f} | {tel['peak_vram_mb']:.0f} |"
        )

    return "\n".join(lines)
