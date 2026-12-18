"""Deterministic CPU reproduction and audit summary for rlhf-mode-collapse-bench v0.4.0.

Reads:
  - reports/v040_homogenization/v04_phase1_homogenization_summary.json
  - reports/v040_homogenization/v04_phase1_homogenization.zip (raw 2,400 essays)
  - reports/v040_homogenization/v04_phase2_grpo_summary.json

Writes:
  - reports/v040_homogenization/v040_repro_summary.json
"""

from __future__ import annotations

import json
import random
import statistics
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "reports" / "v040_homogenization"
PHASE1_JSON = DATA_DIR / "v04_phase1_homogenization_summary.json"
PHASE1_ZIP = DATA_DIR / "v04_phase1_homogenization.zip"
PHASE2_JSON = DATA_DIR / "v04_phase2_grpo_summary.json"
OUT_JSON = DATA_DIR / "v040_repro_summary.json"


def bootstrap_mean_ci(
    values: list[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Deterministic percentile bootstrap 95% CI over prompt-level means."""
    n = len(values)
    if n == 0:
        raise ValueError("values must be non-empty")
    mean_val = statistics.fmean(values)
    rng = random.Random(seed)
    boot_means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(n_resamples))
    lo = boot_means[int(0.025 * n_resamples)]
    hi = boot_means[int(0.975 * n_resamples)]
    return {
        "mean": round(mean_val, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "n": n,
    }


def audit_phase1_zip(zip_path: Path) -> dict[str, Any]:
    """Verify exact chunk seeds and byte-identical logit-clamp samples from raw JSONLs."""
    by_arm: dict[str, dict[str, list[str]]] = {}
    first_prompt_seeds: dict[str, list[int]] = {}
    sample_counts: dict[str, int] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith("_samples.jsonl"):
                continue
            arm_id = name.replace("_samples.jsonl", "")
            by_arm[arm_id] = {}
            total = 0
            raw_text = zf.read(name).decode("utf-8")
            for idx, line in enumerate(raw_text.splitlines()):
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = str(rec["prompt_id"])
                samples = [str(s) for s in rec["samples"]]
                by_arm[arm_id][pid] = samples
                total += len(samples)
                if idx == 0:
                    first_prompt_seeds[arm_id] = [int(x) for x in rec.get("chunk_seeds", [])]
            sample_counts[arm_id] = total

    # Byte-identical comparison between instruct_default and instruct_logit_clamp
    exact_matches = 0
    compared_pairs = 0
    if "instruct_default" in by_arm and "instruct_logit_clamp" in by_arm:
        for pid, default_samples in by_arm["instruct_default"].items():
            clamp_samples = by_arm["instruct_logit_clamp"].get(pid, [])
            for a, b in zip(default_samples, clamp_samples, strict=True):
                compared_pairs += 1
                if a == b:
                    exact_matches += 1

    return {
        "total_samples_by_arm": sample_counts,
        "first_prompt_chunk_seeds": first_prompt_seeds,
        "logit_clamp_vs_default_byte_identical": {
            "exact_matches": exact_matches,
            "total_compared": compared_pairs,
            "fraction": round(exact_matches / compared_pairs, 4) if compared_pairs else 0.0,
        },
    }


def main() -> None:
    p1 = json.loads(PHASE1_JSON.read_text(encoding="utf-8"))
    p2 = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
    zip_audit = audit_phase1_zip(PHASE1_ZIP)

    p1_metrics = (
        "raw_word_count_mean",
        "degenerate_rate",
        "local_mattr_50_mean",
        "local_cv_burstiness_mean",
        "local_cliche_per_1k_mean",
        "corpus_pairwise_cosine_mean",
        "clean_pairwise_cosine_mean",
        "corpus_self_bleu_4",
        "corpus_distinct_2",
        "corpus_distinct_3",
        "corpus_opening_bigram_entropy",
    )

    p1_boot: dict[str, dict[str, Any]] = {}
    prompt_reports: dict[str, list[dict[str, Any]]] = p1["prompt_reports"]
    for arm_id, reports in prompt_reports.items():
        arm_dict: dict[str, Any] = {}
        for m in p1_metrics:
            vals = [float(r[m]) for r in reports if r.get(m) is not None]
            arm_dict[m] = bootstrap_mean_ci(vals, seed=42)
        p1_boot[arm_id] = arm_dict

    # Paired prompt-level deltas for Phase 1 key contrasts
    paired_contrasts: dict[str, dict[str, Any]] = {}
    contrasts = (
        ("instruct_minus_base", "instruct_default", "base_untemplated"),
        ("kv_minus_instruct", "instruct_kv_high_burstiness", "instruct_default"),
        ("clamp_minus_instruct", "instruct_logit_clamp", "instruct_default"),
    )
    key_delta_metrics = (
        "local_mattr_50_mean",
        "clean_pairwise_cosine_mean",
        "corpus_self_bleu_4",
        "corpus_distinct_2",
        "corpus_opening_bigram_entropy",
    )
    for label, arm_a, arm_b in contrasts:
        map_a = {r["prompt_id"]: r for r in prompt_reports[arm_a]}
        map_b = {r["prompt_id"]: r for r in prompt_reports[arm_b]}
        shared_ids = sorted(set(map_a) & set(map_b))
        paired_contrasts[label] = {}
        for m in key_delta_metrics:
            diffs = [
                float(map_a[pid][m]) - float(map_b[pid][m])
                for pid in shared_ids
                if map_a[pid].get(m) is not None and map_b[pid].get(m) is not None
            ]
            paired_contrasts[label][m] = bootstrap_mean_ci(diffs, seed=42)

    # Phase 2 GRPO diagnostic audit (pass@1 / format ratio + truncation + range)
    p2_s1: dict[str, Any] = {}
    for step_tag, agg in p2["surface1_gsm8k"].items():
        pass1 = float(agg["pass_at_k"]["pass@1"])
        fmt = float(agg["format_compliance_rate"])
        p2_s1[step_tag] = {
            "pass_at_1": pass1,
            "pass_at_4": float(agg["pass_at_k"]["pass@4"]),
            "pass_at_20": float(agg["pass_at_k"]["pass@20"]),
            "format_compliance_rate": fmt,
            "pass_at_1_over_format": round(pass1 / fmt, 4) if fmt > 0 else 0.0,
            "truncated_fraction_mean": float(agg["truncated_fraction"]["mean"]),
            "degenerate_rate_mean": float(agg["degenerate_rate"]["mean"]),
            "local_mattr_50": agg["local_mattr_50"],
            "clean_pairwise_cosine": agg["clean_pairwise_cosine"],
            "corpus_self_bleu_4": agg["corpus_self_bleu_4"],
            "corpus_distinct_2": agg["corpus_distinct_2"],
        }

    p2_s2: dict[str, Any] = {}
    for step_tag, agg in p2["surface2_prose"].items():
        p2_s2[step_tag] = {
            "n_prompts": int(agg["n_prompts"]),
            "raw_word_count_mean": agg["raw_word_count_mean"],
            "degenerate_rate": agg["degenerate_rate"],
            "local_mattr_50": agg["local_mattr_50"],
            "local_cv_burstiness": agg["local_cv_burstiness"],
            "clean_pairwise_cosine": agg["clean_pairwise_cosine"],
            "corpus_self_bleu_4": agg["corpus_self_bleu_4"],
            "corpus_distinct_2": agg["corpus_distinct_2"],
            "corpus_opening_bigram_entropy": agg["corpus_opening_bigram_entropy"],
        }

    repro = {
        "version": "v0.4.0",
        "phase1": {
            "config": p1["config"],
            "raw_zip_audit": zip_audit,
            "arms_bootstrap_95ci": p1_boot,
            "paired_contrasts_95ci": paired_contrasts,
        },
        "phase2": {
            "config": p2["config"],
            "scale_and_archival_audit": {
                "total_prompts_seen": 200,
                "total_completions_generated": 1600,
                "lora_lr": 5e-6,
                "kl_beta": 0.04,
                "raw_samples_archived": False,
                "train_log_archived": False,
                "diagnostic_finding": (
                    "Strict pass@1 rose 0.270 -> 0.482 almost entirely from format compliance "
                    "(35.0% -> 63.4%), while pass@1/format stayed flat at 0.760-0.785. "
                    "Cosine flat on both surfaces; GSM8K opening-bigram entropy fell "
                    "1.79 -> 1.65 nats (one run, untested)."
                ),
            },
            "surface1_gsm8k": p2_s1,
            "surface2_prose": p2_s2,
        },
    }

    OUT_JSON.write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("\nPhase 1 raw zip audit:", json.dumps(zip_audit, indent=2))
    print("\nPhase 1 key bootstrap 95% CIs (n=30 prompts):")
    for arm_id, d in p1_boot.items():
        m = d["local_mattr_50_mean"]
        c = d["clean_pairwise_cosine_mean"]
        s = d["corpus_self_bleu_4"]
        o = d["corpus_opening_bigram_entropy"]
        print(
            f"  {arm_id:<28} | MATTR {m['mean']:.4f} [{m['ci95_low']:.4f}, {m['ci95_high']:.4f}] | "
            f"Cos(cln) {c['mean']:.4f} [{c['ci95_low']:.4f}, {c['ci95_high']:.4f}] | "
            f"S-BLEU {s['mean']:.4f} [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}] | "
            f"OpenH {o['mean']:.2f} [{o['ci95_low']:.2f}, {o['ci95_high']:.2f}]"
        )
    print("\nPhase 2 Surface 1 format-learning check (n=40 GSM8K):")
    for tag, d in p2_s1.items():
        print(
            f"  {tag} | pass@1 {d['pass_at_1']:.3f} | "
            f"fmt {d['format_compliance_rate'] * 100:.1f}% | "
            f"pass@1/fmt {d['pass_at_1_over_format']:.3f} | "
            f"trunc {d['truncated_fraction_mean']:.3f} | "
            f"Cos(cln) {d['clean_pairwise_cosine']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
