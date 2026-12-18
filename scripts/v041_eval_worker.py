"""Subprocess-isolated vLLM LoRA evaluation worker for v0.4.1.

Evaluates Step 0 (once, shared across runs) or a single run's checkpoints (50, 100, 150, 200):
  - Primary: fixed 500 GSM8K test problems x 8 samples (lenient + strict + diversity + CIs)
  - Contamination: GSM-Symbolic main (500 instances = 5/template x 100 templates) x 8 at 0 & 200
    (archives instance IDs and model completions ONLY, never CC BY-NC-ND question text)
  - Spread: unbiased pass@k (1, 4, 8, 16, 32, 64) on 100 fixed GSM8K problems x 64 at 0 & 200
  - Confound #9: dumps 30 random rewarded final-window training rollouts for human spot-check
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from stylebench.grpo_rewards import (
    extract_gsm8k_answer,
    extract_gsm8k_lenient_answer,
    format_gsm8k_base_prompt,
    has_gsm8k_format,
    is_gsm8k_correct,
    is_gsm8k_correct_lenient,
)
from stylebench.homogenization import (
    DEFAULT_EMBED_MODEL_ID,
    DEFAULT_EVAL_WORD_CAP,
    compute_mean_pairwise_cosine,
    compute_opening_bigram_entropy,
    detect_degenerate_sample,
    summarize_pass_at_k,
    truncate_to_word_cap,
)

MODEL_ID = "Qwen/Qwen3-1.7B-Base"
STOP_STRINGS = ["\nQuestion:"]


def _load_gsm_symbolic_500() -> list[dict[str, Any]]:
    """Select 500 GSM-Symbolic main instances (5 per template x 100 templates, deterministic)."""
    ds = load_dataset("apple/GSM-Symbolic", "main", split="test")
    by_template: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(ds):
        tid = row.get("original_id", row.get("id", idx))
        if len(by_template[tid]) < 5:
            by_template[tid].append(
                {
                    "row_idx": idx,
                    "original_id": tid,
                    "instance": row.get("instance", len(by_template[tid])),
                    "question": row["question"],
                    "answer": row["answer"],
                }
            )
    selected: list[dict[str, Any]] = []
    for tid in sorted(by_template.keys())[:100]:
        selected.extend(by_template[tid][:5])
    return selected


def _eval_gsm8k_500(
    llm: LLM,
    embed_model: SentenceTransformer,
    rows: list[dict[str, Any]],
    indices: list[int],
    *,
    lora_req: LoRARequest | None,
    out_gz: Path,
    eval_seed: int = 1001,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompts = [format_gsm8k_base_prompt(r["question"]) for r in rows]
    params = SamplingParams(
        n=8,
        temperature=0.8,
        top_p=0.95,
        max_tokens=512,
        stop=STOP_STRINGS,
        seed=eval_seed,
    )
    outputs = llm.generate(prompts, params, lora_request=lora_req)

    lenient_hits = 0
    strict_hits = 0
    fmt_hits = 0
    trunc_hits = 0
    non_trunc_total = 0
    non_trunc_lenient = 0
    word_lengths: list[int] = []
    per_problem_lenient: list[float] = []
    per_problem_open_h: list[float] = []
    per_problem_clean_cos: list[float | None] = []
    total = 0

    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        for orig_idx, row, out in zip(indices, rows, outputs, strict=True):
            gold = row["answer"]
            comps_text = [c.text for c in out.outputs]
            comps_records = []
            prob_len = 0

            trunc_texts = [
                truncate_to_word_cap(t, word_cap=DEFAULT_EVAL_WORD_CAP)[0] for t in comps_text
            ]
            embs = embed_model.encode(
                trunc_texts, normalize_embeddings=True, show_progress_bar=False
            ).tolist()
            clean_idx = [i for i, t in enumerate(trunc_texts) if not detect_degenerate_sample(t)[0]]
            clean_cos = (
                round(compute_mean_pairwise_cosine([embs[i] for i in clean_idx]), 4)
                if len(clean_idx) >= 2
                else None
            )
            open_h = round(compute_opening_bigram_entropy(trunc_texts), 4)
            per_problem_open_h.append(open_h)
            per_problem_clean_cos.append(clean_cos)

            for cand in out.outputs:
                text = cand.text
                ok_len = is_gsm8k_correct_lenient(text, gold)
                ok_str = is_gsm8k_correct(text, gold)
                has_fmt = has_gsm8k_format(text)
                is_trunc = cand.finish_reason == "length"
                wc = len(text.split())
                word_lengths.append(wc)
                lenient_hits += int(ok_len)
                strict_hits += int(ok_str)
                fmt_hits += int(has_fmt)
                trunc_hits += int(is_trunc)
                if not is_trunc:
                    non_trunc_total += 1
                    non_trunc_lenient += int(ok_len)
                prob_len += int(ok_len)
                total += 1
                comps_records.append(
                    {
                        "text": text,
                        "finish_reason": cand.finish_reason,
                        "lenient_pred": extract_gsm8k_lenient_answer(text),
                        "strict_pred": extract_gsm8k_answer(text),
                        "lenient_correct": ok_len,
                        "strict_correct": ok_str,
                    }
                )
            per_problem_lenient.append(round(prob_len / 8.0, 4))
            f.write(
                json.dumps(
                    {"orig_idx": orig_idx, "gold": gold, "completions": comps_records},
                    ensure_ascii=False,
                )
                + "\n"
            )

    sha = hashlib.sha256(out_gz.read_bytes()).hexdigest()
    valid_cos = [c for c in per_problem_clean_cos if c is not None]
    return {
        "n_problems": len(rows),
        "n_samples_per_problem": 8,
        "eval_seed": eval_seed,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "lenient_pass_at_1": round(lenient_hits / total, 4),
        "strict_pass_at_1": round(strict_hits / total, 4),
        "format_rate": round(fmt_hits / total, 4),
        "truncation_rate": round(trunc_hits / total, 4),
        "non_truncated_lenient_acc": (
            round(non_trunc_lenient / non_trunc_total, 4) if non_trunc_total else 0.0
        ),
        "mean_word_length": round(statistics.fmean(word_lengths), 2),
        "gsm8k_opening_bigram_entropy_mean": round(statistics.fmean(per_problem_open_h), 4),
        "gsm8k_clean_cosine_mean": round(statistics.fmean(valid_cos), 4) if valid_cos else None,
        "per_problem_lenient": per_problem_lenient,
        "per_problem_opening_bigram_entropy": per_problem_open_h,
        "per_problem_clean_cosine": per_problem_clean_cos,
        "sha256": sha,
    }


def _eval_gsm_symbolic_500(
    llm: LLM,
    sym_rows: list[dict[str, Any]],
    *,
    lora_req: LoRARequest | None,
    out_gz: Path,
    eval_seed: int = 3003,
) -> dict[str, Any]:
    """Evaluate GSM-Symbolic main 500 x 8. Archives IDs + completions ONLY (no question text)."""
    t0 = time.perf_counter()
    prompts = [format_gsm8k_base_prompt(r["question"]) for r in sym_rows]
    params = SamplingParams(
        n=8,
        temperature=0.8,
        top_p=0.95,
        max_tokens=512,
        stop=STOP_STRINGS,
        seed=eval_seed,
    )
    outputs = llm.generate(prompts, params, lora_request=lora_req)

    lenient_hits = 0
    strict_hits = 0
    trunc_hits = 0
    total = 0
    per_problem_lenient: list[float] = []

    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        for row, out in zip(sym_rows, outputs, strict=True):
            gold = row["answer"]
            gold_norm = extract_gsm8k_answer(gold)
            comps = []
            prob_len = 0
            for cand in out.outputs:
                text = cand.text
                ok_len = is_gsm8k_correct_lenient(text, gold)
                ok_str = is_gsm8k_correct(text, gold)
                lenient_hits += int(ok_len)
                strict_hits += int(ok_str)
                trunc_hits += int(cand.finish_reason == "length")
                prob_len += int(ok_len)
                total += 1
                comps.append(
                    {
                        "text": text,
                        "finish_reason": cand.finish_reason,
                        "lenient_pred": extract_gsm8k_lenient_answer(text),
                        "lenient_correct": ok_len,
                        "strict_correct": ok_str,
                    }
                )
            per_problem_lenient.append(round(prob_len / 8.0, 4))
            # CC BY-NC-ND compliance: write IDs + completions ONLY, never question text
            f.write(
                json.dumps(
                    {
                        "row_idx": row["row_idx"],
                        "original_id": row["original_id"],
                        "instance": row["instance"],
                        "gold_norm": gold_norm,
                        "completions": comps,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    sha = hashlib.sha256(out_gz.read_bytes()).hexdigest()
    return {
        "n_instances": len(sym_rows),
        "n_samples_per_instance": 8,
        "eval_seed": eval_seed,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "lenient_pass_at_1": round(lenient_hits / total, 4),
        "strict_pass_at_1": round(strict_hits / total, 4),
        "truncation_rate": round(trunc_hits / total, 4),
        "per_problem_lenient": per_problem_lenient,
        "sha256": sha,
    }


def _eval_passk_100x64(
    llm: LLM,
    rows: list[dict[str, Any]],
    indices: list[int],
    *,
    lora_req: LoRARequest | None,
    out_gz: Path,
    eval_seed: int = 4004,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompts = [format_gsm8k_base_prompt(r["question"]) for r in rows]
    params = SamplingParams(
        n=64,
        temperature=0.8,
        top_p=0.95,
        max_tokens=512,
        stop=STOP_STRINGS,
        seed=eval_seed,
    )
    outputs = llm.generate(prompts, params, lora_request=lora_req)

    correct_counts: list[int] = []
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        for orig_idx, row, out in zip(indices, rows, outputs, strict=True):
            gold = row["answer"]
            c = 0
            preds = []
            for cand in out.outputs:
                ok = is_gsm8k_correct_lenient(cand.text, gold)
                c += int(ok)
                preds.append(
                    {
                        "lenient_pred": extract_gsm8k_lenient_answer(cand.text),
                        "lenient_correct": ok,
                        "finish_reason": cand.finish_reason,
                    }
                )
            correct_counts.append(c)
            f.write(
                json.dumps(
                    {"orig_idx": orig_idx, "correct_of_64": c, "samples": preds},
                    ensure_ascii=False,
                )
                + "\n"
            )

    sha = hashlib.sha256(out_gz.read_bytes()).hexdigest()
    pass_at_k = summarize_pass_at_k(correct_counts, n_samples=64, ks=(1, 4, 8, 16, 32, 64))
    return {
        "n_problems": len(rows),
        "n_samples_per_problem": 64,
        "eval_seed": eval_seed,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "pass_at_k": pass_at_k,
        "correct_counts": correct_counts,
        "sha256": sha,
    }


def _dump_human_spotcheck_30(run_dir: Path, seed: int) -> None:
    """Sample 30 random lenient-correct completions from step_200 eval (Confound #9)."""
    eval_path = run_dir / "eval" / "gsm8k_test500_step_200.jsonl.gz"
    out_path = run_dir / "human_spotcheck_30_step200.json"
    if out_path.exists() or not eval_path.exists():
        return
    correct_pool: list[dict[str, Any]] = []
    with gzip.open(eval_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for comp in rec.get("completions", []):
                if comp.get("lenient_correct"):
                    correct_pool.append(
                        {
                            "orig_idx": rec["orig_idx"],
                            "gold": rec["gold"],
                            "lenient_pred": comp["lenient_pred"],
                            "strict_correct": comp["strict_correct"],
                            "completion": comp["text"],
                        }
                    )
    rng = random.Random(seed)
    picked = rng.sample(correct_pool, min(30, len(correct_pool)))
    out_path.write_text(json.dumps(picked, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["step0", "run"], required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--test500-ids-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", default="50,100,150,200")
    args = parser.parse_args()

    test500_ids = [int(i) for i in json.loads(args.test500_ids_json.read_text())["indices"]]
    gsm8k_test = load_dataset("openai/gsm8k", "main", split="test")
    test500_rows = [gsm8k_test[i] for i in test500_ids]
    passk100_ids = test500_ids[:100]
    passk100_rows = test500_rows[:100]
    sym500_rows = _load_gsm_symbolic_500()

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        gpu_memory_utilization=0.80,
        max_model_len=2048,
        enable_lora=True,
        max_lora_rank=16,
    )
    embed_model = SentenceTransformer(DEFAULT_EMBED_MODEL_ID, device="cpu")

    if args.mode == "step0":
        s0_dir = args.out_dir / "shared_step0_eval"
        s0_dir.mkdir(parents=True, exist_ok=True)
        done_json = s0_dir / "step0_eval_summary.json"
        if done_json.exists():
            print("[SKIP] shared_step0_eval already complete.")
            return
        print("=== Running shared Step-0 eval (GSM8K-500, GSM-Symbolic-500, pass@k 100x64) ===")
        res_gsm = _eval_gsm8k_500(
            llm,
            embed_model,
            test500_rows,
            test500_ids,
            lora_req=None,
            out_gz=s0_dir / "gsm8k_test500_step000.jsonl.gz",
        )
        res_sym = _eval_gsm_symbolic_500(
            llm,
            sym500_rows,
            lora_req=None,
            out_gz=s0_dir / "gsm_symbolic_500_step000.jsonl.gz",
        )
        res_pk = _eval_passk_100x64(
            llm,
            passk100_rows,
            passk100_ids,
            lora_req=None,
            out_gz=s0_dir / "passk_100x64_step000.jsonl.gz",
        )
        payload = {
            "step": 0,
            "dataset_fingerprints": {
                "gsm8k_test": getattr(gsm8k_test, "_fingerprint", "unknown"),
                "gsm_symbolic_main_count": len(sym500_rows),
            },
            "gsm8k_500": res_gsm,
            "gsm_symbolic_500": res_sym,
            "passk_100x64": res_pk,
        }
        done_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"Step 0 done | GSM8K lenient={res_gsm['lenient_pass_at_1']:.4f} | "
            f"Symbolic lenient={res_sym['lenient_pass_at_1']:.4f} | "
            f"pass@1={res_pk['pass_at_k']['pass@1']:.4f} "
            f"pass@64={res_pk['pass_at_k']['pass@64']:.4f}"
        )
        return

    assert args.run_id, "--run-id is required when --mode run"
    run_dir = args.out_dir / args.run_id
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    steps = [int(s.strip()) for s in args.steps.split(",") if s.strip()]

    summary_path = eval_dir / "run_eval_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {"run_id": args.run_id, "checkpoints": {}}
    )

    for step in steps:
        tag = f"step_{step:03d}"
        if tag in summary["checkpoints"]:
            print(f"[SKIP] {args.run_id} {tag} already evaluated.")
            continue
        adapter_path = ckpt_dir / f"checkpoint-{step}"
        assert adapter_path.exists(), f"Missing adapter checkpoint: {adapter_path}"
        lora_req = LoRARequest(f"{args.run_id}_{tag}", step, str(adapter_path))

        print(f"=== Evaluating {args.run_id} {tag} ===")
        ckpt_res: dict[str, Any] = {
            "gsm8k_500": _eval_gsm8k_500(
                llm,
                embed_model,
                test500_rows,
                test500_ids,
                lora_req=lora_req,
                out_gz=eval_dir / f"gsm8k_test500_{tag}.jsonl.gz",
            )
        }
        if step == max(steps):
            ckpt_res["gsm_symbolic_500"] = _eval_gsm_symbolic_500(
                llm,
                sym500_rows,
                lora_req=lora_req,
                out_gz=eval_dir / f"gsm_symbolic_500_{tag}.jsonl.gz",
            )
            ckpt_res["passk_100x64"] = _eval_passk_100x64(
                llm,
                passk100_rows,
                passk100_ids,
                lora_req=lora_req,
                out_gz=eval_dir / f"passk_100x64_{tag}.jsonl.gz",
            )
        summary["checkpoints"][tag] = ckpt_res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        g = ckpt_res["gsm8k_500"]
        print(
            f"  {args.run_id} {tag} | GSM8K lenient={g['lenient_pass_at_1']:.4f} "
            f"strict={g['strict_pass_at_1']:.4f} openH={g['gsm8k_opening_bigram_entropy_mean']:.4f}"
        )

    _dump_human_spotcheck_30(run_dir, seed=42)
    print(f"=== Finished all evals for {args.run_id} ===")


if __name__ == "__main__":
    main()
