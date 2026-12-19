"""Generate publication-grade, claim-bounded v0.4.1 figures from v041_repro_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
REPRO_JSON = REPO_ROOT / "reports" / "v041_grpo" / "main_runs" / "v041_repro_summary.json"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def make_math_vs_coinflip_plot(repro: dict[str, Any]) -> Path:
    runs = repro["runs"]
    steps = [0, 50, 100, 150, 200]
    tags = [f"step_{s:03d}" for s in steps]
    styles = [
        ("real_seed42", "Real reward (seed 42)", "#2563EB", "o", "-"),
        ("real_seed1337", "Real reward (seed 1337)", "#1D4ED8", "s", "-"),
        ("real_seed2026", "Real reward (seed 2026)", "#0EA5E9", "^", "-"),
        ("coinflip_seed42", "Coin-flip control (seed 42, n=1)", "#DC2626", "D", "--"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: GSM8K-500 lenient pass@1 trajectories
    for rid, lbl, color, marker, ls in styles:
        ys = [runs[rid]["gsm8k_500_trajectory"][t]["lenient_pass_at_1"] * 100 for t in tags]
        ax1.plot(steps, ys, label=lbl, color=color, marker=marker, linestyle=ls, linewidth=2.2)

    ax1.axhline(
        72.0, color="#64748B", linestyle=":", linewidth=1.2, label="Step 0 baseline (72.0%)"
    )
    ax1.set_xticks(steps)
    ax1.set_ylim(67.5, 86.0)
    ax1.set_xlabel("GRPO Optimizer Step (16 prompts x 8 gens / step)", fontsize=9.8)
    ax1.set_ylabel("GSM8K-500 Lenient pass@1 (%)", fontsize=10)
    ax1.set_title(
        "Real GRPO Gains +10.0 to +10.6 pts; Coin Flip Fades After Step 50",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=8.0, framealpha=0.95)

    # Right panel: Paired gains vs Step 0 (GSM8K-500 + GSM-Symbolic cluster-100)
    order = [
        ("real_seed42", "Real\nseed 42"),
        ("real_seed1337", "Real\nseed 1337"),
        ("real_seed2026", "Real\nseed 2026"),
        ("coinflip_seed42", "Coin-flip\n(n=1 ctrl)"),
    ]
    x = list(range(len(order)))
    w = 0.36
    x_g = [i - w / 2 for i in x]
    x_s = [i + w / 2 for i in x]

    g_vals = [runs[k]["gsm8k_500_gain_vs_step0"]["delta"] * 100 for k, _ in order]
    g_lo = [
        (
            runs[k]["gsm8k_500_gain_vs_step0"]["delta"]
            - runs[k]["gsm8k_500_gain_vs_step0"]["ci95_low"]
        )
        * 100
        for k, _ in order
    ]
    g_hi = [
        (
            runs[k]["gsm8k_500_gain_vs_step0"]["ci95_high"]
            - runs[k]["gsm8k_500_gain_vs_step0"]["delta"]
        )
        * 100
        for k, _ in order
    ]

    s_vals = [runs[k]["gsm_symbolic_500_gain_cluster100"]["delta"] * 100 for k, _ in order]
    s_lo = [
        (
            runs[k]["gsm_symbolic_500_gain_cluster100"]["delta"]
            - runs[k]["gsm_symbolic_500_gain_cluster100"]["ci95_low"]
        )
        * 100
        for k, _ in order
    ]
    s_hi = [
        (
            runs[k]["gsm_symbolic_500_gain_cluster100"]["ci95_high"]
            - runs[k]["gsm_symbolic_500_gain_cluster100"]["delta"]
        )
        * 100
        for k, _ in order
    ]

    ax2.bar(
        x_g,
        g_vals,
        width=w,
        color="#2563EB",
        alpha=0.90,
        yerr=[g_lo, g_hi],
        capsize=4,
        ecolor="#1E3A8A",
        label="GSM8K-500 (paired 95% CI)",
    )
    ax2.bar(
        x_s,
        s_vals,
        width=w,
        color="#059669",
        alpha=0.88,
        yerr=[s_lo, s_hi],
        capsize=4,
        ecolor="#064E3B",
        label="GSM-Symbolic (100-template cluster CI)",
    )
    ax2.axhline(0.0, color="#111827", linewidth=1.0)
    ax2.axhline(
        3.0, color="#D97706", linestyle="--", linewidth=1.4, label="Locked threshold T = +3.0 pts"
    )

    for i, (gv, sv, g_h, s_h, g_l, s_l) in enumerate(
        zip(g_vals, s_vals, g_hi, s_hi, g_lo, s_lo, strict=True)
    ):
        yg = gv + g_h + 0.55 if gv >= 0 else gv - g_l - 1.35
        ys = sv + s_h + 0.55 if sv >= 0 else sv - s_l - 1.35
        ax2.text(
            x_g[i],
            yg,
            f"{gv:+.1f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1E3A8A",
            fontweight="bold",
        )
        ax2.text(
            x_s[i],
            ys,
            f"{sv:+.1f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#065F46",
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=9)
    ax2.set_ylim(-6.8, 20.5)
    ax2.set_ylabel("Step 200 minus Step 0 (percentage points)", fontsize=10)
    ax2.set_title(
        "Preregistered Verdict: PASS (All 3 Real Seeds > +3.0 pts)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.95)

    fig.suptitle(
        "v0.4.1 Format-Free GRPO vs. Coin-Flip Control "
        "(Qwen3-1.7B-Base, LoRA r=16, lr=5e-5, beta=0.01, T=3.0 pts)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = ASSETS_DIR / "v041_grpo_math_vs_coinflip.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_format_and_openings_plot(repro: dict[str, Any]) -> Path:
    runs = repro["runs"]
    s0 = repro["step0_baseline"]
    steps = [0, 50, 100, 150, 200]
    tags = [f"step_{s:03d}" for s in steps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: Strict #### format adoption drift under format-free reward
    styles = [
        ("real_seed42", "Real seed 42 (lenient 82.1%)", "#2563EB", "o", "-"),
        ("real_seed1337", "Real seed 1337 (lenient 82.4%)", "#1D4ED8", "s", "-"),
        ("real_seed2026", "Real seed 2026 (lenient 82.6%)", "#7C3AED", "^", "-"),
        ("coinflip_seed42", "Coin-flip control (lenient 70.8%)", "#DC2626", "D", "--"),
    ]
    for rid, lbl, color, marker, ls in styles:
        ys = [runs[rid]["gsm8k_500_trajectory"][t]["strict_pass_at_1"] * 100 for t in tags]
        ax1.plot(steps, ys, label=lbl, color=color, marker=marker, linestyle=ls, linewidth=2.2)

    ax1.set_xticks(steps)
    ax1.set_ylim(0.0, 82.0)
    ax1.set_xlabel("GRPO Optimizer Step", fontsize=9.8)
    ax1.set_ylabel("Strict #### pass@1 (%)", fontsize=10)
    ax1.set_title(
        "#### Format Adoption Varied by Seed (23-74%) at Identical Math",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # Right panel: Opening-bigram concentration (exact top phrases + openH)
    arm_order = [
        ("step_000", "Step 0\n(Base)", s0["opening_audit_step0"], s0["gsm8k_500_openH"]),
        (
            "coinflip_seed42",
            "Coin-flip\n(seed 42)",
            runs["coinflip_seed42"]["opening_audit_step200"],
            runs["coinflip_seed42"]["gsm8k_500_trajectory"]["step_200"]["openH"],
        ),
        (
            "real_seed42",
            "Real\nseed 42",
            runs["real_seed42"]["opening_audit_step200"],
            runs["real_seed42"]["gsm8k_500_trajectory"]["step_200"]["openH"],
        ),
        (
            "real_seed1337",
            "Real\nseed 1337",
            runs["real_seed1337"]["opening_audit_step200"],
            runs["real_seed1337"]["gsm8k_500_trajectory"]["step_200"]["openH"],
        ),
        (
            "real_seed2026",
            "Real\nseed 2026",
            runs["real_seed2026"]["opening_audit_step200"],
            runs["real_seed2026"]["gsm8k_500_trajectory"]["step_200"]["openH"],
        ),
    ]
    tracked = [
        ("let's break", "#7C3AED"),
        ("let's solve", "#2563EB"),
        ("to solve", "#0EA5E9"),
        ("step 1", "#059669"),
    ]
    x = list(range(len(arm_order)))
    bottoms = [0.0] * len(arm_order)
    for phrase, color in tracked:
        heights = []
        for _, _, oa, _ in arm_order:
            pct = next(
                (item["pct"] for item in oa["top5_openings"] if item["bigram"] == phrase), 0.0
            )
            heights.append(pct)
        ax2.bar(
            x, heights, bottom=bottoms, width=0.58, color=color, alpha=0.90, label=f'"{phrase}"'
        )
        bottoms = [b + h for b, h in zip(bottoms, heights, strict=True)]

    other_heights = [max(0.0, 100.0 - b) for b in bottoms]
    ax2.bar(
        x,
        other_heights,
        bottom=bottoms,
        width=0.58,
        color="#CBD5E1",
        alpha=0.85,
        label="Other openings",
    )

    for i, (_, _, _, openh) in enumerate(arm_order):
        ax2.text(
            i,
            102.0,
            f"openH\n{openh:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#111827",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _, _ in arm_order], fontsize=8.8)
    ax2.set_ylim(0.0, 118.0)
    ax2.set_ylabel("Share of 4,000 GSM8K Completions (%)", fontsize=10)
    ax2.set_title(
        "Real Reward Collapsed Answer Openings (-32% to -59%); Starts #### <= 0.1%",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=5, fontsize=7.6, frameon=False)

    fig.suptitle(
        "v0.4.1 Format Drift vs. Genuine Opening-Phrase Concentration "
        "(GSM8K-500, n=4,000 Completions/Arm)",
        fontsize=11.3,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.94))
    out_path = ASSETS_DIR / "v041_format_drift_and_openings.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    repro = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
    p1 = make_math_vs_coinflip_plot(repro)
    p2 = make_format_and_openings_plot(repro)
    print("Generated:", p1)
    print("Generated:", p2)


if __name__ == "__main__":
    main()
