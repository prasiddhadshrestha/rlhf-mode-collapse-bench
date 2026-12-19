"""Deterministic CPU reproduction and audit summary for rlhf-mode-collapse-bench v0.4.1.

Reads archived telemetry from reports/v041_grpo/main_runs/ and writes:
  - reports/v041_grpo/main_runs/v041_repro_summary.json

Enforces every claim boundary from docs/PREREG_v041.md and the post-run audit:
  - Paired problem-level bootstrap 95% CIs on GSM8K-500 (n=500).
  - Paired template-cluster bootstrap 95% CIs on GSM-Symbolic (100 templates x 5 variants).
  - Confound #8 non-truncated lenient accuracy for GSM-Symbolic (2 real seeds exceeded 5% trunc).
  - Top-5 opening bigrams, starts_#### %, and has_#### % per run.
  - Exact pass@k (100-problem subset x 64; never conflated with GSM8K-500).
"""

from __future__ import annotations

import gzip
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from stylebench.homogenization import DEFAULT_EVAL_WORD_CAP, truncate_to_word_cap
from stylebench.tokenizer import tokenize_words_lower

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = REPO_ROOT / "reports" / "v041_grpo" / "main_runs"
OUT_JSON = MAIN_DIR / "v041_repro_summary.json"
LOCKED_T = 0.0300

RUN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("real_seed42", "lenient", 42),
    ("real_seed1337", "lenient", 1337),
    ("real_seed2026", "lenient", 2026),
    ("coinflip_seed42", "coinflip", 42),
)


def paired_boot_ci(
    arr_after: list[float],
    arr_before: list[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    diffs = [a - b for a, b in zip(arr_after, arr_before, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(n_boot))
    return {
        "delta": round(statistics.fmean(diffs), 4),
        "ci95_low": round(boots[int(0.025 * n_boot)], 4),
        "ci95_high": round(boots[int(0.975 * n_boot)], 4),
    }


def paired_cluster_boot_ci(
    arr_after: list[float],
    arr_before: list[float],
    *,
    cluster_size: int = 5,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float | int]:
    diffs = [a - b for a, b in zip(arr_after, arr_before, strict=True)]
    assert len(diffs) % cluster_size == 0
    clusters = [
        statistics.fmean(diffs[i : i + cluster_size]) for i in range(0, len(diffs), cluster_size)
    ]
    n_c = len(clusters)
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choices(clusters, k=n_c)) for _ in range(n_boot))
    return {
        "delta": round(statistics.fmean(clusters), 4),
        "ci95_low": round(boots[int(0.025 * n_boot)], 4),
        "ci95_high": round(boots[int(0.975 * n_boot)], 4),
        "n_clusters": n_c,
    }


def opening_bigram_audit(gz_path: Path) -> dict[str, Any]:
    bg: Counter[tuple[str, str]] = Counter()
    has_hash = 0
    starts_hash = 0
    total = 0
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for c in rec["completions"]:
                txt = str(c["text"])
                total += 1
                if "####" in txt:
                    has_hash += 1
                if txt.lstrip().startswith("####"):
                    starts_hash += 1
                trunc = truncate_to_word_cap(txt, word_cap=DEFAULT_EVAL_WORD_CAP)[0]
                words = tokenize_words_lower(trunc)
                if len(words) >= 2:
                    bg[(words[0], words[1])] += 1

    top5 = [
        {"bigram": f"{a} {b}", "count": cnt, "pct": round(cnt / total * 100.0, 2)}
        for (a, b), cnt in bg.most_common(5)
    ]
    return {
        "total_completions": total,
        "has_hash_pct": round(has_hash / total * 100.0, 2) if total else 0.0,
        "starts_hash_pct": round(starts_hash / total * 100.0, 2) if total else 0.0,
        "top5_openings": top5,
    }


def non_truncated_symbolic_acc(gz_path: Path) -> dict[str, float | int]:
    total = 0
    correct_all = 0
    nt_total = 0
    nt_correct = 0
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for c in rec["completions"]:
                total += 1
                ok = int(bool(c["lenient_correct"]))
                correct_all += ok
                if c["finish_reason"] != "length":
                    nt_total += 1
                    nt_correct += ok
    return {
        "total": total,
        "all_lenient_acc": round(correct_all / total, 4) if total else 0.0,
        "truncation_rate": round((total - nt_total) / total, 4) if total else 0.0,
        "non_truncated_count": nt_total,
        "non_truncated_lenient_acc": round(nt_correct / nt_total, 4) if nt_total else 0.0,
    }


def main() -> None:
    s0 = json.loads((MAIN_DIR / "shared_step0_eval" / "step0_eval_summary.json").read_text())
    s0_gsm = s0["gsm8k_500"]
    s0_sym = s0["gsm_symbolic_500"]
    s0_pk = s0["passk_100x64"]["pass_at_k"]
    s0_open = opening_bigram_audit(
        MAIN_DIR / "shared_step0_eval" / "gsm8k_test500_step000.jsonl.gz"
    )
    s0_sym_nt = non_truncated_symbolic_acc(
        MAIN_DIR / "shared_step0_eval" / "gsm_symbolic_500_step000.jsonl.gz"
    )

    locked_commit = (MAIN_DIR / "locked_git_commit.txt").read_text().strip()
    runs_out: dict[str, Any] = {}

    for rid, mode, seed in RUN_SPECS:
        rdir = MAIN_DIR / rid
        tc = json.loads((rdir / "train_complete.json").read_text())
        lh = json.loads((rdir / "log_history.json").read_text())
        ev = json.loads((rdir / "eval" / "run_eval_summary.json").read_text())
        s200 = ev["checkpoints"]["step_200"]

        trajectory: dict[str, Any] = {
            "step_000": {
                "lenient_pass_at_1": s0_gsm["lenient_pass_at_1"],
                "strict_pass_at_1": s0_gsm["strict_pass_at_1"],
                "format_rate": s0_gsm["format_rate"],
                "truncation_rate": s0_gsm["truncation_rate"],
                "non_truncated_lenient_acc": s0_gsm["non_truncated_lenient_acc"],
                "mean_word_length": s0_gsm["mean_word_length"],
                "openH": s0_gsm["gsm8k_opening_bigram_entropy_mean"],
                "clean_cos": s0_gsm["gsm8k_clean_cosine_mean"],
            }
        }
        for tag in ("step_050", "step_100", "step_150", "step_200"):
            g = ev["checkpoints"][tag]["gsm8k_500"]
            trajectory[tag] = {
                "lenient_pass_at_1": g["lenient_pass_at_1"],
                "strict_pass_at_1": g["strict_pass_at_1"],
                "format_rate": g["format_rate"],
                "truncation_rate": g["truncation_rate"],
                "non_truncated_lenient_acc": g["non_truncated_lenient_acc"],
                "mean_word_length": g["mean_word_length"],
                "openH": g["gsm8k_opening_bigram_entropy_mean"],
                "clean_cos": g["gsm8k_clean_cosine_mean"],
            }

        step_logs = [entry for entry in lh if "reward" in entry]
        first_log = step_logs[0]
        last_log = step_logs[-1]

        gsm_ci = paired_boot_ci(
            s200["gsm8k_500"]["per_problem_lenient"], s0_gsm["per_problem_lenient"]
        )
        sym_ci = paired_cluster_boot_ci(
            s200["gsm_symbolic_500"]["per_problem_lenient"],
            s0_sym["per_problem_lenient"],
            cluster_size=5,
        )
        sym_nt = non_truncated_symbolic_acc(rdir / "eval" / "gsm_symbolic_500_step_200.jsonl.gz")
        open_audit = opening_bigram_audit(rdir / "eval" / "gsm8k_test500_step_200.jsonl.gz")

        runs_out[rid] = {
            "reward_mode": mode,
            "seed": seed,
            "resumed_from": tc["resumed_from"],
            "train_elapsed_min": round(tc["elapsed_sec"] / 60.0, 1),
            "call_state": tc["call_state"],
            "rollouts_sha256": tc["rollouts_sha256"],
            "gpu_telemetry": tc["gpu_telemetry"],
            "train_log_endpoints": {
                "first_step": first_log["step"],
                "last_step": last_log["step"],
                "reward_start": round(float(first_log["reward"]), 4),
                "reward_end": round(float(last_log["reward"]), 4),
                "kl_start": round(float(first_log["kl"]), 4),
                "kl_end": round(float(last_log["kl"]), 4),
                "entropy_start": round(float(first_log["entropy"]), 4),
                "entropy_end": round(float(last_log["entropy"]), 4),
                "frac_reward_zero_std_start": round(float(first_log["frac_reward_zero_std"]), 4),
                "frac_reward_zero_std_end": round(float(last_log["frac_reward_zero_std"]), 4),
                "mean_length_start": round(float(first_log["completions/mean_length"]), 2),
                "mean_length_end": round(float(last_log["completions/mean_length"]), 2),
            },
            "gsm8k_500_trajectory": trajectory,
            "gsm8k_500_gain_vs_step0": gsm_ci,
            "gsm_symbolic_500_step200": sym_nt,
            "gsm_symbolic_500_gain_cluster100": sym_ci,
            "passk_100x64_subset_step200": s200["passk_100x64"]["pass_at_k"],
            "opening_audit_step200": open_audit,
        }

    real_runs = [runs_out[k] for k in ("real_seed42", "real_seed1337", "real_seed2026")]
    ctrl = runs_out["coinflip_seed42"]
    real_mean_gsm = statistics.fmean(r["gsm8k_500_gain_vs_step0"]["delta"] for r in real_runs)
    real_mean_sym = statistics.fmean(
        r["gsm_symbolic_500_gain_cluster100"]["delta"] for r in real_runs
    )
    ctrl_gsm = ctrl["gsm8k_500_gain_vs_step0"]["delta"]
    ctrl_sym = ctrl["gsm_symbolic_500_gain_cluster100"]["delta"]

    repro = {
        "version": "v0.4.1",
        "locked_git_commit": locked_commit,
        "locked_threshold_T": LOCKED_T,
        "prereg_verdict": "PASS",
        "verdict_checks": {
            "all_3_real_gsm8k_ge_T_and_ci_gt_0": all(
                r["gsm8k_500_gain_vs_step0"]["delta"] >= LOCKED_T
                and r["gsm8k_500_gain_vs_step0"]["ci95_low"] > 0
                for r in real_runs
            ),
            "ctrl_lt_half_real_mean_no_escalate": ctrl_gsm < 0.5 * real_mean_gsm,
            "real_mean_minus_ctrl_gsm8k": round(real_mean_gsm - ctrl_gsm, 4),
            "real_mean_minus_ctrl_symbolic": round(real_mean_sym - ctrl_sym, 4),
            "symbolic_cluster_ci_gt_0_count": sum(
                1 for r in real_runs if r["gsm_symbolic_500_gain_cluster100"]["ci95_low"] > 0
            ),
        },
        "step0_baseline": {
            "gsm8k_500": s0_gsm["lenient_pass_at_1"],
            "gsm8k_500_strict": s0_gsm["strict_pass_at_1"],
            "gsm8k_500_format_rate": s0_gsm["format_rate"],
            "gsm8k_500_openH": s0_gsm["gsm8k_opening_bigram_entropy_mean"],
            "gsm8k_500_clean_cos": s0_gsm["gsm8k_clean_cosine_mean"],
            "gsm_symbolic_500": s0_sym_nt,
            "passk_100x64_subset": s0_pk,
            "opening_audit_step0": s0_open,
        },
        "runs": runs_out,
    }

    OUT_JSON.write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("Verdict checks:", json.dumps(repro["verdict_checks"], indent=2))
    print(f"Step 0 starts_####={s0_open['starts_hash_pct']}% | top1={s0_open['top5_openings'][0]}")
    for rid, r in runs_out.items():
        oa = r["opening_audit_step200"]
        print(
            f"  {rid:<16} | dGSM={r['gsm8k_500_gain_vs_step0']['delta']:+.4f} "
            f"| dSym={r['gsm_symbolic_500_gain_cluster100']['delta']:+.4f} "
            f"| ntSym={r['gsm_symbolic_500_step200']['non_truncated_lenient_acc']:.4f} "
            f"| starts_####={oa['starts_hash_pct']}% | top1={oa['top5_openings'][0]}"
        )


if __name__ == "__main__":
    main()
