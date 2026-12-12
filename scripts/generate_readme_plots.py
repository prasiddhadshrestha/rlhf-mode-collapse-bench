"""Generate publication-grade README figures directly from verified reports/ JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def _metric_ai_mean(comparisons: list[dict], metric: str) -> float:
    for row in comparisons:
        if row["metric"] == metric:
            return float(row["ai_mean"])
    raise KeyError(f"Metric {metric!r} not found")


def _metric_human_mean(comparisons: list[dict], metric: str) -> float:
    for row in comparisons:
        if row["metric"] == metric:
            return float(row["human_mean"])
    raise KeyError(f"Metric {metric!r} not found")


def plot_burstiness_wall_and_goodhart() -> Path:
    m2 = json.loads((REPORTS / "module2_qwen3_results.json").read_text(encoding="utf-8"))
    m3 = json.loads((REPORTS / "module3_memory_ladder.json").read_text(encoding="utf-8"))
    s5 = json.loads((REPORTS / "v03_stage5_human_summary.json").read_text(encoding="utf-8"))

    human_b = _metric_human_mean(
        m3["tiers"]["instruct_baseline"]["stylometry"]["comparisons"], "cv_burstiness"
    )
    base_b = _metric_ai_mean(
        m2["preset_runs"]["base_raw"]["stylometry"]["comparisons"], "cv_burstiness"
    )
    inst_b = _metric_ai_mean(
        m2["preset_runs"]["instruct_default"]["stylometry"]["comparisons"], "cv_burstiness"
    )
    minp_b = _metric_ai_mean(
        m2["preset_runs"]["instruct_min_p"]["stylometry"]["comparisons"], "cv_burstiness"
    )
    logit_b = _metric_ai_mean(
        m2["preset_runs"]["instruct_logit_clamp"]["stylometry"]["comparisons"], "cv_burstiness"
    )
    kv_b = _metric_ai_mean(
        m3["tiers"]["context_prompting_kv"]["stylometry"]["comparisons"], "cv_burstiness"
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: The Burstiness Wall
    labels = [
        "Human\n(Public Domain)",
        "Base\n(Pre-RLHF)",
        "Instruct\n(RLHF)",
        "Min-P\n(T=1.1)",
        "Logit Bias\n(-3.0)",
        "KV\nPrompting",
    ]
    vals = [human_b, base_b, inst_b, minp_b, logit_b, kv_b]
    colors = ["#0f766e", "#2563eb", "#dc2626", "#ef4444", "#f97316", "#7c3aed"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.7)

    ax1.axhline(0.28, color="#b91c1c", linestyle="--", linewidth=1.2, alpha=0.85)
    ax1.annotate(
        "Decoding Physics Wall (~0.28)",
        xy=(3.0, 0.28),
        xytext=(3.0, 0.42),
        color="#991b1b",
        fontsize=8.8,
        fontweight="bold",
        ha="center",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.1},
    )
    ax1.axhline(human_b, color="#0f766e", linestyle=":", linewidth=1.2, alpha=0.8)

    for bar, v in zip(bars, vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.014,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0.0, 0.66)
    ax1.set_ylabel("Sentence-Length Burstiness (CV)", fontsize=10, fontweight="bold")
    ax1.set_title(
        "A. The Burstiness Wall (Qwen3-4B)\nRLHF halves variance; only KV breaks ~0.28",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Goodhart Split (30-Pair Blind Human Eval on Qwen3-8B KV)
    metrics = [
        ("Sentence Flow\n(13W / 7L, 10T)", "flow", "#059669"),
        ("Naturalness [Primary]\n(11W / 11L, 8T)", "naturalness", "#d97706"),
        ("Specificity\n(9W / 13L, 8T)", "specificity", "#dc2626"),
    ]
    y_pos = np.arange(len(metrics))
    rates = [s5[k]["decisive_preference_rate"] * 100.0 for _, k, _ in metrics]
    lo_err = [
        (s5[k]["decisive_preference_rate"] - s5[k]["wilson_95_ci"][0]) * 100.0
        for _, k, _ in metrics
    ]
    hi_err = [
        (s5[k]["wilson_95_ci"][1] - s5[k]["decisive_preference_rate"]) * 100.0
        for _, k, _ in metrics
    ]
    m_colors = [c for _, _, c in metrics]

    ax2.barh(
        y_pos,
        rates,
        height=0.50,
        color=m_colors,
        alpha=0.88,
        edgecolor="#0f172a",
        linewidth=0.7,
        xerr=[lo_err, hi_err],
        capsize=5,
        error_kw={"elinewidth": 1.3, "ecolor": "#334155"},
    )
    ax2.axvline(50.0, color="#64748b", linestyle=":", linewidth=1.2, label="50% Coin Flip")
    ax2.axvline(
        65.0, color="#0f766e", linestyle="--", linewidth=1.4, label="65% Preregistered Gate"
    )

    for yi, r, (_, k, _) in zip(y_pos, rates, metrics, strict=True):
        verdict = "PASS" if s5[k]["passes_65pct_min20_rule"] else "FAIL"
        ci_hi = s5[k]["wilson_95_ci"][1] * 100.0
        ax2.text(
            ci_hi + 2.0,
            yi,
            f"{r:.1f}% ({verdict})",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for lbl, _, _ in metrics], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 105.0)
    ax2.set_xlabel(
        "Blind Human Decisive Win Rate (%) + Wilson 95% CI", fontsize=9.8, fontweight="bold"
    )
    ax2.set_title(
        "B. The Goodhart Split (Qwen3-8B KV, 30 Blind Pairs)\n"
        "Automated rhythm wins, overall naturalness ties",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    out = ASSETS / "burstiness_wall_goodhart_split.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_style_vs_reasoning_tradeoff() -> Path:
    s3 = json.loads((REPORTS / "v03_stage3_dpo_ablation_results.json").read_text(encoding="utf-8"))
    s4 = json.loads(
        (REPORTS / "v03_stage4_generalization_results.json").read_text(encoding="utf-8")
    )

    # Qwen3-4B (Stage 3: DPO-286 Combined)
    q4_base = s3["conditions"]["matched_baseline"]
    q4_dpo = s3["conditions"]["dpo_286_combined"]
    q4_dpo_cliche_pct = (
        (q4_dpo["cliche_per_1k_n30"]["mean"] - q4_base["cliche_per_1k_n30"]["mean"])
        / q4_base["cliche_per_1k_n30"]["mean"]
        * 100.0
    )
    q4_dpo_gsm = q4_dpo["gsm8k_paired_vs_baseline"]["delta_questions"]

    # Qwen3-8B (Stage 4: KV & DPO-286 Combined)
    q8 = s4["models"]["Qwen/Qwen3-8B"]
    q8_base = q8["matched_baseline"]
    q8_kv = q8["kv_high_burstiness"]
    q8_dpo = q8["dpo_286_combined"]
    q8_kv_cliche_pct = (
        (q8_kv["cliche_per_1k_n30"]["mean"] - q8_base["cliche_per_1k_n30"]["mean"])
        / q8_base["cliche_per_1k_n30"]["mean"]
        * 100.0
    )
    q8_dpo_cliche_pct = (
        (q8_dpo["cliche_per_1k_n30"]["mean"] - q8_base["cliche_per_1k_n30"]["mean"])
        / q8_base["cliche_per_1k_n30"]["mean"]
        * 100.0
    )
    q8_kv_gsm = q8_kv["gsm8k_paired_vs_baseline"]["delta_questions"]
    q8_dpo_gsm = q8_dpo["gsm8k_paired_vs_baseline"]["delta_questions"]
    q8_dpo_mattr = q8_dpo["mattr_50_n30"]["mean"]

    # Mistral-7B (Stage 4: KV & DPO-286 Combined)
    m7 = s4["models"]["mistralai/Mistral-7B-Instruct-v0.3"]
    m7_base = m7["matched_baseline"]
    m7_kv = m7["kv_high_burstiness"]
    m7_dpo = m7["dpo_286_combined"]
    m7_kv_cliche_pct = (
        (m7_kv["cliche_per_1k_n30"]["mean"] - m7_base["cliche_per_1k_n30"]["mean"])
        / m7_base["cliche_per_1k_n30"]["mean"]
        * 100.0
    )
    m7_dpo_cliche_pct = (
        (m7_dpo["cliche_per_1k_n30"]["mean"] - m7_base["cliche_per_1k_n30"]["mean"])
        / m7_base["cliche_per_1k_n30"]["mean"]
        * 100.0
    )
    m7_kv_gsm = m7_kv["gsm8k_paired_vs_baseline"]["delta_questions"]
    m7_dpo_gsm = m7_dpo["gsm8k_paired_vs_baseline"]["delta_questions"]
    m7_dpo_mattr = m7_dpo["mattr_50_n30"]["mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    entries = [
        ("Qwen3-4B\nDPO-286", q4_dpo_cliche_pct, q4_dpo_gsm, "#dc2626", "Guardrail FAIL"),
        ("Qwen3-8B\nKV Prompt", q8_kv_cliche_pct, q8_kv_gsm, "#0f766e", "PASS (MATTR 0.848)"),
        (
            "Qwen3-8B\nDPO-286",
            q8_dpo_cliche_pct,
            q8_dpo_gsm,
            "#d97706",
            f"MATTR Collapse ({q8_dpo_mattr:.3f})",
        ),
        ("Mistral-7B\nKV Prompt", m7_kv_cliche_pct, m7_kv_gsm, "#7c3aed", "No Transfer (-7/50)"),
        (
            "Mistral-7B\nDPO-286",
            m7_dpo_cliche_pct,
            m7_dpo_gsm,
            "#991b1b",
            f"Collapse (MATTR {m7_dpo_mattr:.3f})",
        ),
    ]
    x = np.arange(len(entries))
    cliche_deltas = [e[1] for e in entries]
    gsm_deltas = [e[2] for e in entries]
    colors = [e[3] for e in entries]

    # Left panel: Cliche reduction (%)
    b1 = ax1.bar(x, cliche_deltas, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.7)
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    for bar, v in zip(b1, cliche_deltas, strict=True):
        y_txt = v - 4.0 if v < 0 else v + 3.0
        va = "top" if v < 0 else "bottom"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            f"{v:+.1f}%",
            ha="center",
            va=va,
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=8.8)
    ax1.set_ylim(-115.0, 38.0)
    ax1.set_ylabel("Cliché Rate Change vs. Baseline (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "A. Style Gain: Cliché Reduction (Lower is Better)\nDPO-286 crushes clichés on paper",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Reasoning Cost (GSM8K-50 delta)
    ax2.axhspan(-2.0, 1.5, color="#dcfce7", alpha=0.55, label="Safe Guardrail (>= -2/50)")
    ax2.axhline(
        -2.0, color="#b91c1c", linestyle="--", linewidth=1.3, label="Guardrail Limit (-2/50)"
    )
    ax2.axhline(0.0, color="#334155", linewidth=1.0)

    b2 = ax2.bar(x, gsm_deltas, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.7)
    for bar, v, (_, _, _, _, note) in zip(b2, gsm_deltas, entries, strict=True):
        y_num = v - 0.35 if v == -1 else v - 0.55
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_num,
            f"{v:+d}/50",
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
            bbox={
                "boxstyle": "square,pad=0.08",
                "facecolor": "#ffffff",
                "edgecolor": "none",
                "alpha": 0.75,
            }
            if v == -1
            else None,
        )
        if note.startswith("PASS"):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                0.35,
                "PASS",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0f766e",
            )
        elif "MATTR" in note:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                0.35,
                note.split("(")[0].strip(),
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#b45309",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([e[0] for e in entries], fontsize=8.8)
    ax2.set_ylim(-20.0, 2.2)
    ax2.set_ylabel(
        "GSM8K-50 Reasoning Delta (Questions vs. Baseline)", fontsize=9.8, fontweight="bold"
    )
    ax2.set_title(
        "B. Reasoning & Fluency Tax Across Models\n"
        "Weights break math or vocabulary; KV protects Qwen3-8B",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    out = ASSETS / "style_vs_reasoning_tradeoff.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    p1 = plot_burstiness_wall_and_goodhart()
    p2 = plot_style_vs_reasoning_tradeoff()
    print(f"Generated:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
