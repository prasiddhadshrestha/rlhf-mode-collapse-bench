"""Stage 5: Blind 30-pair human naturalness evaluation generator and scorer."""

from __future__ import annotations

import html
import json
import math
import random
from pathlib import Path
from typing import Any


def build_blind_eval_pack(
    raw_outputs_jsonl: Path,
    *,
    model_id: str = "Qwen/Qwen3-8B",
    baseline_condition: str = "matched_baseline",
    intervention_condition: str = "kv_high_burstiness",
    seed: int = 42,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """Build 30 blind, order-randomized A/B pairs and a separate secret key."""
    rows = [
        json.loads(line)
        for line in raw_outputs_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_by_prompt: dict[str, str] = {}
    int_by_prompt: dict[str, str] = {}
    for row in rows:
        if row.get("model_id") != model_id or row.get("seed") != 42:
            continue
        pid = row["prompt_id"]
        if row["condition"] == baseline_condition and pid not in base_by_prompt:
            base_by_prompt[pid] = row["text"]
        elif row["condition"] == intervention_condition and pid not in int_by_prompt:
            int_by_prompt[pid] = row["text"]

    prompt_ids = sorted(set(base_by_prompt) & set(int_by_prompt))
    if len(prompt_ids) != 30:
        raise ValueError(f"Expected 30 matched prompts, found {len(prompt_ids)}.")

    rng = random.Random(seed)
    visible_pairs: list[dict[str, str]] = []
    secret_key: dict[str, dict[str, str]] = {}
    for idx, pid in enumerate(prompt_ids, start=1):
        swap = rng.random() < 0.5
        if swap:
            text_a, text_b = int_by_prompt[pid], base_by_prompt[pid]
            map_a, map_b = intervention_condition, baseline_condition
        else:
            text_a, text_b = base_by_prompt[pid], int_by_prompt[pid]
            map_a, map_b = baseline_condition, intervention_condition
        visible_pairs.append(
            {
                "pair_num": str(idx),
                "prompt_id": pid,
                "response_a": text_a,
                "response_b": text_b,
            }
        )
        secret_key[pid] = {"A": map_a, "B": map_b}
    return visible_pairs, secret_key


def render_blind_eval_html(visible_pairs: list[dict[str, str]], out_html: Path) -> Path:
    """Render a zero-dependency local HTML blind rating UI (no condition labels)."""
    pairs_json = json.dumps(visible_pairs, ensure_ascii=True)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Stage 5 Blind Human Evaluation (30 Pairs)</title>
<style>
  body {{
    font-family: system-ui, -apple-system, sans-serif;
    max-width: 1100px; margin: 24px auto; padding: 0 16px;
    background: #0f1115; color: #e6e8ec;
  }}
  .bar {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 16px; padding: 12px 16px;
    background: #171a21; border: 1px solid #2a303c; border-radius: 8px;
  }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .card {{
    background: #171a21; border: 1px solid #2a303c;
    border-radius: 8px; padding: 16px; line-height: 1.55; white-space: pre-wrap;
  }}
  .controls {{
    margin-top: 16px; padding: 16px; background: #171a21;
    border: 1px solid #2a303c; border-radius: 8px; display: grid; gap: 12px;
  }}
  .row {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  button {{
    padding: 8px 14px; border-radius: 6px; border: 1px solid #3a4252;
    background: #222733; color: #e6e8ec; cursor: pointer;
  }}
  button.active {{
    background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600;
  }}
  button.primary {{
    background: #16a34a; border-color: #22c55e; color: #fff; font-weight: 600;
  }}
  .label {{ min-width: 170px; font-weight: 600; color: #9aa4b2; }}
</style>
</head>
<body>
<div class="bar">
  <div>
    <strong>Stage 5 Blind Naturalness Eval</strong> &middot;
    <span id="counter">1 / {len(visible_pairs)}</span> (<span id="pid"></span>)
  </div>
  <div class="row">
    <button onclick="prev()">Prev</button>
    <button onclick="next()">Next</button>
    <button class="primary" onclick="exportRatings()">Export Ratings JSON</button>
  </div>
</div>
<div class="grid">
  <div class="card"><h3>Response A</h3><div id="respA"></div></div>
  <div class="card"><h3>Response B</h3><div id="respB"></div></div>
</div>
<div class="controls">
  <div class="row"><span class="label">Primary (Naturalness):</span>
    <button id="nat_A" onclick="setRating('naturalness','A')">A is more natural</button>
    <button id="nat_B" onclick="setRating('naturalness','B')">B is more natural</button>
    <button id="nat_Tie" onclick="setRating('naturalness','Tie')">Tie</button>
  </div>
  <div class="row"><span class="label">Secondary (Specificity):</span>
    <button id="spec_A" onclick="setRating('specificity','A')">A</button>
    <button id="spec_B" onclick="setRating('specificity','B')">B</button>
    <button id="spec_Tie" onclick="setRating('specificity','Tie')">Tie</button>
  </div>
  <div class="row"><span class="label">Secondary (Sentence Flow):</span>
    <button id="flow_A" onclick="setRating('flow','A')">A</button>
    <button id="flow_B" onclick="setRating('flow','B')">B</button>
    <button id="flow_Tie" onclick="setRating('flow','Tie')">Tie</button>
  </div>
</div>
<script>
const PAIRS = {pairs_json};
const ratings = JSON.parse(localStorage.getItem('v03_stage5_ratings') || '{{}}');
let idx = 0;
function render() {{
  const p = PAIRS[idx];
  document.getElementById('counter').textContent = (idx + 1) + ' / ' + PAIRS.length;
  document.getElementById('pid').textContent = p.prompt_id;
  document.getElementById('respA').textContent = p.response_a;
  document.getElementById('respB').textContent = p.response_b;
  const r = ratings[p.prompt_id] || {{}};
  for (const [prefix, field] of [['nat','naturalness'],['spec','specificity'],['flow','flow']]) {{
    for (const val of ['A','B','Tie']) {{
      document.getElementById(prefix + '_' + val).classList.toggle('active', r[field] === val);
    }}
  }}
}}
function setRating(field, val) {{
  const pid = PAIRS[idx].prompt_id;
  ratings[pid] = ratings[pid] || {{ prompt_id: pid }};
  ratings[pid][field] = val;
  localStorage.setItem('v03_stage5_ratings', JSON.stringify(ratings));
  render();
}}
function prev() {{ if (idx > 0) {{ idx--; render(); }} }}
function next() {{ if (idx < PAIRS.length - 1) {{ idx++; render(); }} }}
function exportRatings() {{
  const arr = PAIRS.map(p => ratings[p.prompt_id] || {{ prompt_id: p.prompt_id }});
  const missing = arr.filter(x => !x.naturalness).length;
  if (
    missing > 0 &&
    !confirm(missing + ' pairs are missing Primary Naturalness ratings. Export anyway?')
  ) return;
  const blob = new Blob([JSON.stringify(arr, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'v03_stage5_human_ratings.json';
  a.click();
}}
render();
</script>
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def _wilson_ci(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def score_blind_human_ratings(
    ratings: list[dict[str, str]],
    secret_key: dict[str, dict[str, str]],
    *,
    intervention_condition: str = "kv_high_burstiness",
    baseline_condition: str = "matched_baseline",
) -> dict[str, Any]:
    """Score Stage 5 blind ratings against preregistered >= 65% decisive preference rule."""
    summary: dict[str, Any] = {}
    for dim in ("naturalness", "specificity", "flow"):
        int_wins = 0
        base_wins = 0
        ties = 0
        for row in ratings:
            pid = row["prompt_id"]
            choice = row.get(dim)
            if choice == "Tie":
                ties += 1
            elif choice in ("A", "B"):
                mapped = secret_key[pid][choice]
                if mapped == intervention_condition:
                    int_wins += 1
                elif mapped == baseline_condition:
                    base_wins += 1
        decisive = int_wins + base_wins
        pref_rate = round(int_wins / decisive, 4) if decisive > 0 else 0.0
        ci_lo, ci_hi = _wilson_ci(int_wins, decisive)
        summary[dim] = {
            "intervention_wins": int_wins,
            "baseline_wins": base_wins,
            "ties": ties,
            "decisive_count": decisive,
            "decisive_preference_rate": pref_rate,
            "wilson_95_ci": [ci_lo, ci_hi],
            "passes_65pct_min20_rule": (decisive >= 20 and pref_rate >= 0.65),
        }
    return summary


_ = html.escape  # reserved for future server-side rendering
