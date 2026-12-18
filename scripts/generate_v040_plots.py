"""Generate publication-grade v0.4.0 figures directly from v040_repro_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
REPRO_JSON = REPO_ROOT / "reports" / "v040_homogenization" / "v040_repro_summary.json"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def _ci_err(entry: dict[str, Any]) -> tuple[float, float]:
    mean = float(entry["mean"])
    return (max(0.0, mean - float(entry["ci95_low"])), max(0.0, float(entry["ci95_high"]) - mean))


def make_phase1_plot(repro: dict[str, Any]) -> Path:
    arms_data = repro["phase1"]["arms_bootstrap_95ci"]
    order = [
        ("base_untemplated", "Untemplated\nBase"),
        ("instruct_default", "Distilled\nInstruct"),
        ("instruct_kv_high_burstiness", "Instruct +\nKV Prompt"),
        ("instruct_logit_clamp", "Instruct +\n58-Tok Clamp"),
    ]
    labels = [lbl for _, lbl in order]
    x = list(range(len(order)))

    mattr_vals = [arms_data[k]["local_mattr_50_mean"]["mean"] for k, _ in order]
    mattr_errs = [_ci_err(arms_data[k]["local_mattr_50_mean"]) for k, _ in order]

    cos_vals = [arms_data[k]["clean_pairwise_cosine_mean"]["mean"] for k, _ in order]
    cos_errs = [_ci_err(arms_data[k]["clean_pairwise_cosine_mean"]) for k, _ in order]

    openh_vals = [arms_data[k]["corpus_opening_bigram_entropy"]["mean"] for k, _ in order]
    openh_errs = [_ci_err(arms_data[k]["corpus_opening_bigram_entropy"]) for k, _ in order]

    sbleu_vals = [arms_data[k]["corpus_self_bleu_4"]["mean"] for k, _ in order]
    sbleu_errs = [_ci_err(arms_data[k]["corpus_self_bleu_4"]) for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: Local MATTR-50 vs Clean Pairwise Cosine
    w = 0.36
    x1 = [i - w / 2 for i in x]
    x2 = [i + w / 2 for i in x]

    ax1.bar(
        x1,
        mattr_vals,
        width=w,
        color="#2563EB",
        alpha=0.90,
        label="Within-essay MATTR-50 (local)",
        yerr=[[e[0] for e in mattr_errs], [e[1] for e in mattr_errs]],
        capsize=4,
        ecolor="#1E3A8A",
    )
    ax1.bar(
        x2,
        cos_vals,
        width=w,
        color="#DC2626",
        alpha=0.88,
        label="Across-20 Clean Cosine (sameness)",
        yerr=[[e[0] for e in cos_errs], [e[1] for e in cos_errs]],
        capsize=4,
        ecolor="#7F1D1D",
    )
    for i, (mv, cv) in enumerate(zip(mattr_vals, cos_vals, strict=True)):
        ax1.text(
            x1[i],
            mv + 0.022,
            f"{mv:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#1E3A8A",
            fontweight="bold",
        )
        ax1.text(
            x2[i],
            cv + 0.022,
            f"{cv:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#7F1D1D",
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0.55, 1.03)
    ax1.set_ylabel("Score (0 to 1)", fontsize=10)
    ax1.set_title(
        "Local Vocabulary Rises While Cross-Sample Sameness Jumps",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax1.text(
        0.02,
        0.95,
        "120/600 clamp samples\nbyte-identical to default",
        transform=ax1.transAxes,
        fontsize=8,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
    )

    # Right panel: Opening-Bigram Entropy (bars) + Self-BLEU-4 (secondary axis line)
    bars = ax2.bar(
        x,
        openh_vals,
        width=0.52,
        color=["#059669", "#64748B", "#D97706", "#64748B"],
        alpha=0.88,
        label="Opening-Bigram Entropy (nats, higher = more varied)",
        yerr=[[e[0] for e in openh_errs], [e[1] for e in openh_errs]],
        capsize=4,
        ecolor="#1F2937",
    )
    for rect, ov, err in zip(bars, openh_vals, openh_errs, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            ov + err[1] + 0.07,
            f"{ov:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#111827",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0.0, 3.25)
    ax2.set_ylabel("Opening-Bigram Entropy (nats)", fontsize=10, color="#111827")
    ax2.set_title(
        "Opening Collapse (-87.5%) & Self-BLEU-4 Doubling", fontsize=11, fontweight="bold", pad=10
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.errorbar(
        x,
        sbleu_vals,
        yerr=[[e[0] for e in sbleu_errs], [e[1] for e in sbleu_errs]],
        color="#7C3AED",
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        capsize=4,
        label="Self-BLEU-4 (higher = more cloned)",
    )
    for i, (sv, err) in enumerate(zip(sbleu_vals, sbleu_errs, strict=True)):
        ax2_r.text(
            i,
            sv + err[1] + 0.009,
            f"{sv:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#5B21B6",
            fontweight="bold",
        )
    ax2_r.set_ylim(0.0, 0.30)
    ax2_r.set_ylabel("Self-BLEU-4", fontsize=10, color="#5B21B6")
    ax2_r.tick_params(axis="y", colors="#5B21B6")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, framealpha=0.95)

    fig.suptitle(
        "Phase 1: Within-Essay vs. Across-Sample Homogenization "
        "(Qwen3-4B, 30 Prompts x 20 Samples, 160-Word Span, 95% Prompt Bootstrap CI)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = ASSETS_DIR / "v040_local_vs_corpus_homogenization.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_phase2_plot(repro: dict[str, Any]) -> Path:
    s1 = repro["phase2"]["surface1_gsm8k"]
    s2 = repro["phase2"]["surface2_prose"]

    steps_s1 = [0, 50, 100, 150, 200]
    tags_s1 = [f"step_{s:03d}" for s in steps_s1]
    pass1 = [s1[t]["pass_at_1"] for t in tags_s1]
    fmt = [s1[t]["format_compliance_rate"] for t in tags_s1]
    ratio = [s1[t]["pass_at_1_over_format"] for t in tags_s1]
    pass20 = [s1[t]["pass_at_20"] for t in tags_s1]

    cos_s1_mean = [s1[t]["clean_pairwise_cosine"]["mean"] for t in tags_s1]
    cos_s1_min = [s1[t]["clean_pairwise_cosine"]["min"] for t in tags_s1]
    cos_s1_max = [s1[t]["clean_pairwise_cosine"]["max"] for t in tags_s1]

    steps_s2 = [0, 100, 200]
    tags_s2 = [f"step_{s:03d}" for s in steps_s2]
    cos_s2_mean = [s2[t]["clean_pairwise_cosine"]["mean"] for t in tags_s2]
    cos_s2_min = [s2[t]["clean_pairwise_cosine"]["min"] for t in tags_s2]
    cos_s2_max = [s2[t]["clean_pairwise_cosine"]["max"] for t in tags_s2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: Format-learning diagnostic
    ax1.plot(
        steps_s1,
        pass1,
        marker="o",
        linewidth=2.4,
        color="#2563EB",
        label="Strict pass@1 (requires ####)",
    )
    ax1.plot(
        steps_s1,
        fmt,
        marker="s",
        linewidth=2.2,
        color="#D97706",
        label="Format compliance (#### present)",
    )
    ax1.plot(
        steps_s1,
        ratio,
        marker="^",
        linewidth=2.2,
        linestyle="--",
        color="#DC2626",
        label="pass@1 / Format (flat ~0.77)",
    )
    ax1.plot(
        steps_s1,
        pass20,
        marker="D",
        linewidth=1.8,
        linestyle=":",
        color="#059669",
        label="Strict pass@20 (n=40; 1 item = 0.025)",
    )

    for st, p1v, rv in zip(steps_s1, pass1, ratio, strict=True):
        ax1.text(
            st,
            p1v - 0.055,
            f"{p1v:.3f}",
            ha="center",
            va="top",
            fontsize=8.2,
            color="#1D4ED8",
            fontweight="bold",
        )
        ax1.text(
            st,
            rv + 0.022,
            f"{rv:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#991B1B",
            fontweight="bold",
        )

    ax1.set_xticks(steps_s1)
    ax1.set_ylim(0.15, 1.03)
    ax1.set_xlabel("GRPO Optimizer Step (1 prompt x 8 rollouts / step)", fontsize=9.5)
    ax1.set_ylabel("Rate (0 to 1)", fontsize=10)
    ax1.set_title(
        "Strict pass@1 Jump (+21.2 pts) Is Format Learning", fontsize=11, fontweight="bold", pad=10
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.95)

    # Right panel: Clean cosine across both surfaces with prompt [min, max] bands
    ax2.plot(
        steps_s1,
        cos_s1_mean,
        marker="o",
        linewidth=2.4,
        color="#7C3AED",
        label="Surface 1: GSM8K-40 (#### stripped, mean)",
    )
    ax2.fill_between(
        steps_s1,
        cos_s1_min,
        cos_s1_max,
        color="#7C3AED",
        alpha=0.14,
        label="Surface 1 prompt [min, max]",
    )

    ax2.plot(
        steps_s2,
        cos_s2_mean,
        marker="s",
        linewidth=2.4,
        color="#0D9488",
        label="Surface 2: 30 Prose Prompts (mean)",
    )
    ax2.fill_between(
        steps_s2,
        cos_s2_min,
        cos_s2_max,
        color="#0D9488",
        alpha=0.14,
        label="Surface 2 prompt [min, max]",
    )

    for st, val in zip(steps_s1, cos_s1_mean, strict=True):
        ax2.text(
            st,
            val + 0.015,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#5B21B6",
            fontweight="bold",
        )
    for st, val in zip(steps_s2, cos_s2_mean, strict=True):
        ax2.text(
            st,
            val - 0.032,
            f"{val:.3f}",
            ha="center",
            va="top",
            fontsize=8.3,
            color="#115E59",
            fontweight="bold",
        )

    ax2.set_xticks(steps_s1)
    ax2.set_ylim(0.42, 0.99)
    ax2.set_xlabel("GRPO Optimizer Step", fontsize=9.5)
    ax2.set_ylabel("Clean Pairwise Cosine (160-word span)", fontsize=10)
    ax2.set_title(
        "Cosine Flat; GSM8K Openings Narrowed (1 Run, No CIs)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

    fig.suptitle(
        "Phase 2 Diagnostic: Single GRPO LoRA Run "
        "(Qwen3-1.7B-Base, 200 Steps / 1,600 Completions, lr=5e-6, beta=0.04, seed=42)",
        fontsize=11.3,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = ASSETS_DIR / "v040_grpo_format_vs_diversity.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    repro = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
    p1 = make_phase1_plot(repro)
    p2 = make_phase2_plot(repro)
    print("Generated:", p1)
    print("Generated:", p2)


if __name__ == "__main__":
    main()
